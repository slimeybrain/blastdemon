/**
 * BlastDaemon PropertyGrid
 * High-density, two-column key-value property inspector (HyperMesh / ParaView paradigm).
 * Features [Parameters] and [Display] tabs, collapsible accordions, unified numeric casting,
 * popover documentation tooltips, and mandatory model invalidation triggers.
 */

import { StateManager, NODE_DEFAULT_PARAMETERS, getMeshDisplayHTML, getMPMDisplayHTML, getFEMDisplayHTML, getGeometryDisplayHTML, getCouplerDisplayHTML, getTelemetryDisplayHTML, getEntityStatsHTML, resolveMeshCounts, resolveMPMCounts, resolveFEMCounts, resolveFEMObjectVoxelAndTopology, resolveLinkedFEMVoxelMesh, resolveGeometryCounts, resolveCouplerCounts, resolveTelemetryCounts, syncMPMMaterialParameters, getMaterialPresetDiff, formatMaterialSummary, MaterialPresetDiffItem, NON_PHYSICAL_NODE_TYPES, DISPLAY_ONLY_KEYS, getCompatibleMaterialsForNode, resolveSliceDomainBounds, canonicalizeQuantity, getSliceAxisLabel, resolveResourcePath, getLSDynaDeckMeta, parseParamBool } from './state-manager.js';
import { Node, NodeType, SimulationState, isDomainMesh3DNode, isDomainMesh2DNode, isParticleDomain3DNode, isParticleObject3DNode, isModelSphContext, resolveParticleSolverMode } from './types.js';
import { HostFileBrowserModal, FileFilterPreset, showRecentFoldersQuickMenu, recordRecentFolder } from './host-file-browser.js';
import { GaugeManagerModal } from './gauge-manager-modal.js';
import { FEMSetupModal } from './fem-setup-modal.js';
import { syncModelFEMSetup, FEMSetupConfig, FEMSectionType, syncFEMPartAndNodeParams, sectionTypeToTopology, normalizeFEMHourglassModel } from './fem-setup-types.js';
import { MPM_MATERIAL_PRESET_NAMES, MPM_MATERIAL_PRESETS, getExplosiveCompositionTable, getConstitutiveModels, getPresetsForConstitutiveModel, getCategorizedPresetsForModel, getDefaultPresetForModel } from './mpm-presets.js';
import { getParameterInfo, getNodeDefinition, getNodeDescription as getMasterNodeDescription, showParameterPopover, showNodeDetailsModal, getSolverBadgeHTML, getSolverScope, shouldSkipNodeParameter, PARAMETER_DEFINITIONS, resolveModelContext } from './parameter-definitions.js';
import { TRANSFER_SCHEME_OPTIONS_INHERITING, TRANSFER_SCHEME_OPTIONS_EXPLICIT } from './transfer-scheme.js';
import { PARTICLE_DISTRIBUTION_OPTIONS_INHERITING, PARTICLE_DISTRIBUTION_OPTIONS_EXPLICIT, BOUNDARY_FILLING_OPTIONS_INHERITING, BOUNDARY_FILLING_OPTIONS_EXPLICIT, resolveParticleDistribution, resolveBoundaryFilling, resolveParticlePpc } from './particle-seeding.js';
import { NUMERIC_KEYS as SCHEMA_NUMERIC_KEYS, SPH_DISCRETE_OPTIONS } from './param-schema.js';

export const EXPLOSIVE_PRESETS: Record<string, Record<string, number>> = getExplosiveCompositionTable();

const NUMERIC_KEYS = new Set([
    ...SCHEMA_NUMERIC_KEYS,
    'domain_radius', 'cell_size', 'atm_pressure', 'atm_temperature', 'initial_temperature',
    'water_temperature', 'soil_temperature', 'air_temperature',
    'charge_mass', 'rho', 'detonation_energy', 'jwl_A', 'jwl_B',
    'jwl_R1', 'jwl_R2', 'jwl_omega', 'det_vel', 'cfl', 'endtime',
    'afterburn_energy', 'afterburn_fuel_fraction', 'afterburn_stoich_ratio',
    'afterburn_ignition_temp', 'afterburn_tau_chem', 'afterburn_c_edc', 'afterburn_tau_expansion',
    'afterburn_ambient_o2_fraction', 'ambient_o2_fraction',
    'spatial_order', 'temporal_order', 'gamma', 'plot_stride', 'refresh_rate',
    'ascii_precision', 'step_interval', 'time_interval', 'downsample_stride', 'sampling_stride_steps',
    'external_probe_count', 'external_bounds_xmin', 'external_bounds_xmax', 'external_bounds_ymin', 'external_bounds_ymax', 'external_bounds_zmin', 'external_bounds_zmax',
    'external_bounds_min_x', 'external_bounds_max_x', 'external_bounds_min_y', 'external_bounds_max_y', 'external_bounds_min_z', 'external_bounds_max_z',
    'erosion_min_density', 'erosion_min_density_ratio', 'tessellation_max_edge',
    'clip_z_min', 'clip_z_max', 'initial_velocity_x', 'initial_velocity_y', 'initial_velocity_z', 'initial_velocity_r',
    'lysmer_cp', 'lysmer_cs', 'lysmer_normal_relaxation', 'lysmer_rho', 'lysmer_shear_relaxation', 'lysmer_tol',
    'lysmer_x_min', 'lysmer_x_max', 'lysmer_y_min', 'lysmer_y_max', 'lysmer_z_min', 'lysmer_z_max',
    'telemetry_channel', 'telemetry_interval_ms', 'vtk_step_interval', 'fps',
    'nr', 'nz', 'min_r', 'max_r', 'min_z', 'max_z', 'explosive_x', 'explosive_y', 'explosive_z', 'explosive_radius', 'remap_radius', 'explosive_r',
    'charge_r', 'charge_z', 'charge_radius', 'charge_height', 'charge_aspect_ratio',
    'detonator_r', 'detonator_z', 'detonator_radius', 'detonator_x', 'detonator_y', 'time_delay', 'detonator_time',
    'trigger_r', 'trigger_z', 'trigger_radius', 'trigger_x', 'trigger_y',
    'ideal_gamma', 'ideal_rho_0', 'ideal_e_0', 'high_rho', 'ambient_rho', 'ambient_p',
    'nx', 'ny', 'nz', 'xmax', 'ymax', 'zmax',
    'charge_x', 'charge_y', 'charge_z', 'charge_lx', 'charge_ly', 'charge_lz',
    'charge_rot_x', 'charge_rot_y', 'charge_rot_z',
    'detonator_x', 'detonator_y', 'detonator_z', 'trigger_x', 'trigger_y', 'trigger_z', 'xmin', 'ymin', 'zmin',
    'scale_factor',
    'min_y', 'max_y', 'min_val', 'max_val', 'stl_min_val', 'stl_max_val', 'obstacles_min_val', 'obstacles_max_val', 'ambientLevel', 'specularIntensity', 'gauge_size', 'gauge_opacity', 'stl_opacity', 'obstacles_opacity', 'grid_opacity',
    'charge_opacity', 'detonators_size', 'detonator_size', 'detonators_opacity', 'detonator_opacity', 'triggers_size', 'trigger_size', 'triggers_opacity', 'trigger_opacity',
    'amr_max_levels', 'amr_threshold', 'amr_coarsen_ratio', 'amr_tile_size',
    'center_x', 'center_y', 'center_z', 'size_x', 'size_y', 'size_z', 'radius', 'height', 'length',
    'offset', 'stride',
    'pos_x', 'pos_y', 'pos_z', 'size_x', 'size_y', 'size_z', 'vel_x', 'vel_y', 'vel_z', 'radius', 'inner_radius',
    'scale_x', 'scale_y', 'scale_z',
    'rot_x', 'rot_y', 'rot_z',
    'stl_scale_x', 'stl_scale_y', 'stl_scale_z', 'stl_pos_x', 'stl_pos_y', 'stl_pos_z', 'stl_rot_x', 'stl_rot_y', 'stl_rot_z',
    'angular_vel', 'angular_vel_x', 'angular_vel_y', 'angular_vel_z',
    'density', 'youngs_modulus', 'poissons_ratio', 'yield_stress', 'hardening_modulus',
    'failure_strain', 'tensile_failure_stress', 'erosion_strain', 'erosion_stress',
    'jc_A', 'jc_B', 'jc_n', 'jc_C', 'jc_m', 'jc_eps0_dot', 'jc_d1', 'jc_d2', 'jc_d3', 'jc_d4', 'jc_d5', 'T_melt', 'T_room', 'Cp',
    'weibull_modulus', 'weibull_scale', 'weibull_ref_volume', 'weibull_corr_length', 'weibull_seed',
    'mg_gamma0', 'mg_c0', 'mg_s',
    'ppc',
    'mpmParticleDiameter', 'mpmParticleSize', 'mpmParticleMinVal', 'mpmParticleMaxVal', 'mpmParticleOpacity', 'flip_blend',
    'dem_friction', 'dem_restitution', 'dem_contact_scale', 'dem_velocity_threshold',
    'hourglass_coeff', 'bulk_viscosity_b1', 'bulk_viscosity_b2', 'timestep_erosion_factor', 'min_volume_ratio', 'max_volume_ratio', 'max_damage', 'failed_bulking_limit', 'crack_open_erosion_ratio', 'pinball_radius_scale', 'voxel_size', 'voxel_origin_x', 'voxel_origin_y', 'voxel_origin_z', 'shared_grid_id', 'contact_stiffness', 'contact_penalty_scale', 'friction_static', 'friction_kinetic', 'contact_damping', 'cohesive_fracture_energy', 'node_merge_tolerance',
    'mpm_particles_per_failed_element', 'material_heterogeneity', 'debris_velocity_smoothing', 'debris_clumping', 'debris_max_clump_size', 'random_seed', 'rebar_diameter', 'rebar_area', 'beamRadius', 'beam_radius', 'beam_area', 'diameter', 'cross_section_area', 'node1_x', 'node1_y', 'node1_z', 'node2_x', 'node2_y', 'node2_z', 'beamMinVal', 'beamMaxVal',
    'femMinVal', 'femMaxVal', 'femOpacity', 'femContourLevels', 'sliceContourLevels', 'beamContourLevels', 'mpmContourLevels', 'vacuum_density', 'vacuum_pressure', 'fsi_rho_vac', 'fsi_p_vac', 'uncovering_tolerance',
    'fc', 'ft', 'G_f', 'moisture_content', 'dif_cap_compression', 'dif_cap_tension',
    'rht_A', 'rht_N', 'rht_B', 'rht_M', 'rht_Q0', 'rht_BQ', 'rht_D1', 'rht_D2',
    'rht_p_crush', 'rht_p_lock', 'rht_alpha0', 'rht_n_comp', 'rht_betac', 'rht_deltat', 'rht_f_el_c',
    'kc_a0', 'kc_a1', 'kc_a2', 'kc_a0y', 'kc_a1y', 'kc_a2y', 'kc_a1r', 'kc_a2r', 'kc_b1', 'kc_omega',
    'cscm_alpha', 'cscm_theta', 'cscm_lambda', 'cscm_beta', 'cscm_R', 'cscm_X0', 'cscm_W', 'cscm_D1', 'cscm_D2',
    'cs_C', 'cs_P', 'ideal_R',
    'yeoh_c10', 'yeoh_c20', 'yeoh_c30', 'mr_c10', 'mr_c01', 'k_bulk',
    'cdp_f_t0', 'cdp_f_c0', 'cdp_g_f', 'cdp_l_ch',
    'hill_F', 'hill_G', 'hill_H', 'hill_L', 'hill_M', 'hill_N', 'hill_sigma_y0',
    'cap_X0', 'cap_W', 'cap_D1', 'cap_D2', 'cap_R',
    'hb_sigma_ci', 'hb_mi', 'hb_gsi', 'hb_D',
    'foam_plateau_stress', 'foam_densification_strain', 'foam_alpha', 'foam_hardening',
    'jh2_sigma_hel', 'jh2_p_hel', 'jh2_t_max', 'jh2_A', 'jh2_N', 'jh2_B', 'jh2_M', 'jh2_C',
    'jh2_D1', 'jh2_D2', 'jh2_K1', 'jh2_K2', 'jh2_K3', 'jh2_beta',
    'sg_Y0', 'sg_Ymax', 'sg_beta', 'sg_n', 'sg_bp', 'sg_bT',
    'tait_gamma', 'tait_B', 'tait_rho0', 'tait_c0', 'tait_p_cav', 'tait_p0', 'tait_viscosity', 'tait_gruneisen', 'tait_variant',
    'dp_cohesion', 'dp_friction_angle', 'dp_dilatancy_angle', 'dp_tensile_cutoff', 'dp_hardening_modulus',
    'soil_density', 'soil_friction_angle', 'soil_cohesion', 'k0_earth_pressure', 'friction_angle', 'cohesion', 'dilation_angle', 'tensile_cutoff',
    'davis_c0', 'davis_s1', 'davis_gamma0', 'davis_cv', 'davis_t0', 'davis_rho0',
    'davis_a', 'davis_b', 'davis_k', 'davis_vc', 'davis_pc', 'davis_q_det',
    'crest_b1', 'crest_c1', 'crest_m1', 'crest_b2', 'crest_c2', 'crest_c3', 'crest_m2', 'crest_s0', 'crest_s_threshold', 'crest_awe_K0s', 'crest_awe_A1', 'crest_awe_A2', 'crest_awe_A3', 'crest_awe_B1', 'crest_awe_B2', 'crest_awe_B3', 'crest_awe_fc', 'crest_awe_delta', 'crest_awe_Gamma1', 'crest_awe_Gamma2', 'crest_awe_gamma00', 'crest_awe_m', 'crest_awe_c0', 'crest_awe_c1', 'crest_awe_c2', 'crest_awe_c3', 'crest_awe_c6', 'crest_awe_c8', 'crest_awe_c9', 'crest_awe_c10', 'crest_awe_c11', 'crest_awe_c12', 'crest_awe_c13',
    'initiation_radius', 'booster_overpressure',
    'roi_xmin', 'roi_xmax', 'roi_ymin', 'roi_ymax', 'roi_zmin', 'roi_zmax', 'volume_stride', 'slice_stride', 'compression_level',
    'nonlocal_radius', 'anisotropy_ratio', 'anisotropy_dir_x', 'anisotropy_dir_y', 'anisotropy_dir_z',
    'aoRadius', 'aoIntensity', 'aoBias', 'opacity', 'rebarRadius', 'viewport_refresh_rate'
]);

export class PropertyGrid {
    public container: HTMLElement;
    public rootElement!: HTMLElement;
    private stateManager: StateManager;
    private currentNodeId: string | null = null;
    private activeTab: 'parameters' | 'display' = 'parameters';
    private collapsedAccordions: Set<string> = new Set();
    private stateListener: () => void;
    private inPlaceListener: (nodeId: string, parameters: Record<string, any>) => void;
    private selectionListener: (nodeId: string | null) => void;
    private sliceSelectionListener: (sliceIdx: number | null) => void;
    private gaugeSelectionListener: (gaugeIdx: number | null) => void;

    private lastRenderedNodeId: string | null = null;
    private lastRenderedNodeType: string | null = null;
    private lastRenderedSliceIdx: number | null = null;
    private lastRenderedGaugeIdx: number | null = null;
    private lastRenderedFEMEntityKey: string | null = null;
    private lastRenderedTab: 'parameters' | 'display' = 'parameters';
    private gaugeSearchQuery: string = '';
    private selectedPrimitiveIndexMap: Map<string, number> = new Map();
    private renderRafId: number | null = null;

    constructor(container: HTMLElement | string, stateManager: StateManager) {
        if (typeof container === 'string') {
            const el = document.getElementById(container);
            if (!el) throw new Error(`[PropertyGrid] Container #${container} not found`);
            this.container = el;
        } else {
            this.container = container;
        }

        this.stateManager = stateManager;
        this.currentNodeId = this.stateManager.getSelectedNodeId();

        this.stateListener = () => {
            if (this.renderRafId !== null) return;
            this.renderRafId = requestAnimationFrame(() => {
                this.renderRafId = null;
                this.render(false);
            });
        };
        this.inPlaceListener = (nodeId, _params) => {
            const selectedNode = this.getSelectedNode();
            const vpNode = this.getActiveViewportNode(selectedNode || undefined);
            if (this.currentNodeId === nodeId || vpNode?.id === nodeId || this.activeTab === 'display') {
                this.render(false);
            } else {
                this.updateLiveStats();
            }
        };
        this.selectionListener = (nodeId) => {
            if (this.currentNodeId !== nodeId) {
                this.currentNodeId = nodeId;
                this.render(true);
            }
        };

        this.sliceSelectionListener = () => {
            this.render(true);
        };

        this.gaugeSelectionListener = () => {
            this.render(true);
        };

        this.stateManager.onStateChange(this.stateListener);
        this.stateManager.onInPlaceParameterChange(this.inPlaceListener);
        this.stateManager.onSelectionChange(this.selectionListener);
        this.stateManager.onSliceSelectionChange(this.sliceSelectionListener);
        this.stateManager.onGaugeSelectionChange(this.gaugeSelectionListener);
        this.stateManager.onFEMEntitySelectionChange(() => this.render(true));
        this.stateManager.onDerivedStatsChanged(() => this.updateLiveStats());

        this.buildBaseUI();
        this.render();
    }

    private buildBaseUI(): void {
        this.rootElement = document.createElement('div');
        this.rootElement.className = 'property-grid-root';
        this.rootElement.tabIndex = -1;
        this.container.innerHTML = '';
        this.container.appendChild(this.rootElement);
    }

    public attachTo(container: HTMLElement): void {
        this.container = container;
        if (!this.container.contains(this.rootElement)) {
            this.container.innerHTML = '';
            this.container.appendChild(this.rootElement);
        }
        this.render();
    }

    public setSelectedNode(nodeId: string | null): void {
        if (this.currentNodeId === nodeId) return;
        this.currentNodeId = nodeId;
        this.render(true);
    }

    public render(forceFull: boolean = false): void {
        if (forceFull && this.renderRafId !== null) {
            cancelAnimationFrame(this.renderRafId);
            this.renderRafId = null;
        }
        this.currentNodeId = this.stateManager.getSelectedNodeId();
        const selectedSliceIdx = this.stateManager.getSelectedSliceIndex();
        const selectedGaugeIdx = this.stateManager.getSelectedGaugeIndex();
        const selectedFEMEntity = this.stateManager.getSelectedFEMEntity();
        const femEntityKey = selectedFEMEntity ? `${selectedFEMEntity.type}:${selectedFEMEntity.id}` : null;

        const state = this.stateManager.getCurrentState();
        let node = state?.nodes.find(n => n.id === this.currentNodeId);
        if (!node) {
            const allModels = this.stateManager.getAllModels();
            for (const m of allModels) {
                node = m.nodes.find(n => n.id === this.currentNodeId);
                if (node) break;
            }
        }

        if (!this.currentNodeId) {
            this.lastRenderedNodeId = null;
            this.lastRenderedSliceIdx = null;
            this.lastRenderedGaugeIdx = null;
            this.lastRenderedFEMEntityKey = null;
            this.rootElement.innerHTML = `
                <div class="property-grid-empty">
                    <div class="empty-icon">🔍</div>
                    <div class="empty-text">No entity selected</div>
                    <div class="empty-hint">Select an item in the Pipeline Browser to inspect and modify properties.</div>
                </div>
            `;
            return;
        }

        if (!node) {
            this.lastRenderedNodeId = null;
            this.lastRenderedSliceIdx = null;
            this.lastRenderedGaugeIdx = null;
            this.lastRenderedFEMEntityKey = null;
            this.rootElement.innerHTML = `
                <div class="property-grid-empty not-found">
                    <div class="empty-icon">⚠️</div>
                    <div class="empty-text">Entity not found</div>
                </div>
            `;
            return;
        }

        // Check if the focused item/slice/gauge/femEntity/tab is the same as the previous render
        const isSameEntity = (this.currentNodeId === this.lastRenderedNodeId) &&
                             (node.type === this.lastRenderedNodeType) &&
                             (selectedSliceIdx === this.lastRenderedSliceIdx) &&
                             (selectedGaugeIdx === this.lastRenderedGaugeIdx) &&
                             (femEntityKey === this.lastRenderedFEMEntityKey) &&
                             (this.activeTab === this.lastRenderedTab);

        const existingBody = this.rootElement.querySelector('.property-grid-body') as HTMLElement;

        // FAST-PATH: If this is the same entity, same slice/gauge, same tab, and not forced full,
        // synchronize values in-place without touching or rebuilding the DOM!
        if (!forceFull && isSameEntity && existingBody && !femEntityKey) {
            this.syncValuesInPlace(node);
            return;
        }

        let savedScrollTop = 0;
        if (isSameEntity && existingBody) {
            savedScrollTop = existingBody.scrollTop || this.rootElement?.scrollTop || this.container?.scrollTop || 0;
        }

        this.lastRenderedNodeId = this.currentNodeId;
        this.lastRenderedNodeType = node.type;
        this.lastRenderedSliceIdx = selectedSliceIdx;
        this.lastRenderedGaugeIdx = selectedGaugeIdx;
        this.lastRenderedFEMEntityKey = femEntityKey;
        this.lastRenderedTab = this.activeTab;

        this.rootElement.innerHTML = '';

        // 1. Header Card (Entity Type, ID, Badges, Popover)
        const header = this.createEntityHeader(node);
        this.rootElement.appendChild(header);

        // 2. Tab Navigation ([Parameters] | [Display])
        const tabNav = this.createTabNavigation();
        this.rootElement.appendChild(tabNav);

        // 3. Tab Body
        const bodyContainer = document.createElement('div');
        bodyContainer.className = 'property-grid-body scrollable';

        if (this.activeTab === 'parameters') {
            this.renderParametersTab(bodyContainer, node);
        } else {
            this.renderDisplayTab(bodyContainer, node);
        }

        this.rootElement.appendChild(bodyContainer);

        if (savedScrollTop > 0) {
            bodyContainer.scrollTop = savedScrollTop;
            requestAnimationFrame(() => {
                if (bodyContainer) {
                    bodyContainer.scrollTop = savedScrollTop;
                }
            });
        }
    }

    private getSlicesForNode(node?: Node | null): any[] {
        if (node && node.type !== 'Telemetry3DViewport' && !isDomainMesh3DNode(node.type)) {
            return [];
        }
        if (node?.parameters?.slices && Array.isArray(node.parameters.slices) && node.parameters.slices.length > 0) {
            return node.parameters.slices;
        }
        const activeModel = this.stateManager.getActiveModel();
        const vpNode = activeModel?.nodes.find(n => n.type === 'Telemetry3DViewport');
        if (vpNode?.parameters?.slices && Array.isArray(vpNode.parameters.slices) && vpNode.parameters.slices.length > 0) {
            return vpNode.parameters.slices;
        }
        const domainNode = activeModel?.nodes.find(n => isDomainMesh3DNode(n.type));
        if (domainNode?.parameters?.slices && Array.isArray(domainNode.parameters.slices) && domainNode.parameters.slices.length > 0) {
            return domainNode.parameters.slices;
        }
        return node?.parameters?.slices || vpNode?.parameters?.slices || [];
    }

    private createEntityHeader(node: Node): HTMLElement {
        const selectedSliceIdx = this.stateManager.getSelectedSliceIndex();
        const slices = this.getSlicesForNode(node);
        if (selectedSliceIdx !== null && (node.type === 'Telemetry3DViewport' || isDomainMesh3DNode(node.type)) && (slices.length > 0 || node.parameters.slices)) {
            const slice = slices[selectedSliceIdx] || { axis: 'xy', offset: 0.0, quantity: 'pressure' };
            const axisLabel = getSliceAxisLabel(slice.axis);

            const header = document.createElement('div');
            header.className = 'property-grid-header';

            const topRow = document.createElement('div');
            topRow.className = 'header-top-row';

            const titleBox = document.createElement('div');
            titleBox.className = 'header-title-box';

            const typeTitle = document.createElement('span');
            typeTitle.className = 'header-type-title';
            typeTitle.textContent = `🥞 Slice Plane (${axisLabel})`;

            const infoBtn = document.createElement('button');
            infoBtn.className = 'header-info-btn';
            infoBtn.textContent = 'ℹ';
            infoBtn.title = 'View Slice Plane Sampling & Orthogonal Sectioning Documentation';
            infoBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                showNodeDetailsModal('Telemetry3DViewport');
            });

            titleBox.appendChild(typeTitle);
            titleBox.appendChild(infoBtn);

            const idBadge = document.createElement('span');
            idBadge.className = 'header-id-badge';
            idBadge.textContent = `Slice #${selectedSliceIdx}`;
            idBadge.title = `Index ${selectedSliceIdx} on ${node.id}`;

            const closeSliceBtn = document.createElement('button');
            closeSliceBtn.className = 'header-info-btn';
            closeSliceBtn.textContent = '✕';
            closeSliceBtn.title = 'Close Slice Inspector and return to Node Properties';
            closeSliceBtn.style.color = '#ff6666';
            closeSliceBtn.style.marginLeft = '6px';
            closeSliceBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                this.stateManager.setSelectedSliceIndex(null);
            });

            topRow.appendChild(titleBox);
            topRow.appendChild(idBadge);
            topRow.appendChild(closeSliceBtn);

            const nameRow = document.createElement('div');
            nameRow.className = 'header-name-row';

            const nameLabel = document.createElement('span');
            nameLabel.className = 'header-name-label';
            nameLabel.textContent = 'Name:';

            const nameInput = document.createElement('input');
            nameInput.type = 'text';
            nameInput.className = 'header-name-input';
            const defaultName = slice.name || `Slice #${selectedSliceIdx} (${axisLabel})`;
            nameInput.value = defaultName;
            nameInput.placeholder = defaultName;
            nameInput.title = 'Slice plane custom name';
            nameInput.addEventListener('focus', () => nameInput.select());
            nameInput.addEventListener('change', () => {
                const newName = nameInput.value.trim();
                slice.name = newName || defaultName;
                const updated = [...slices];
                updated[selectedSliceIdx] = { ...slice, name: newName || defaultName };
                this.stateManager.updateNodeParametersInPlace(node.id, { slices: updated });
                (window as any).transportController?.onSliceConfigChange?.(updated);
            });

            nameRow.appendChild(nameLabel);
            nameRow.appendChild(nameInput);

            const badgeRow = document.createElement('div');
            badgeRow.className = 'header-badge-row';
            badgeRow.innerHTML = `<span class="scope-badge" style="background: rgba(0, 210, 255, 0.15); color: #00d2ff; border: 1px solid rgba(0, 210, 255, 0.35);">POST-PROCESSING · 2D CUT-PLANE</span>`;

            header.appendChild(topRow);
            header.appendChild(nameRow);
            header.appendChild(badgeRow);

            return header;
        }

        const header = document.createElement('div');
        header.className = 'property-grid-header';

        const topRow = document.createElement('div');
        topRow.className = 'header-top-row';

        const titleBox = document.createElement('div');
        titleBox.className = 'header-title-box';

        const typeTitle = document.createElement('span');
        typeTitle.className = 'header-type-title';
        typeTitle.textContent = node.type;

        const infoBtn = document.createElement('button');
        infoBtn.className = 'header-info-btn';
        infoBtn.textContent = 'ℹ';
        infoBtn.title = 'View engineering formulation & governing equations';
        infoBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            showNodeDetailsModal(node.type);
        });

        titleBox.appendChild(typeTitle);
        titleBox.appendChild(infoBtn);

        const idBadge = document.createElement('span');
        idBadge.className = 'header-id-badge';
        idBadge.textContent = node.id;
        idBadge.title = 'Immutable Internal Entity ID';

        topRow.appendChild(titleBox);
        topRow.appendChild(idBadge);

        // Editable Entity Name row (independent of immutable internal node.id)
        const nameRow = document.createElement('div');
        nameRow.className = 'header-name-row';

        const nameLabel = document.createElement('span');
        nameLabel.className = 'header-name-label';
        nameLabel.textContent = 'Name:';

        const nameInput = document.createElement('input');
        nameInput.type = 'text';
        nameInput.className = 'header-name-input';
        nameInput.value = node.parameters.name || node.id;
        nameInput.placeholder = node.id;
        nameInput.title = 'Custom entity name (independent of immutable internal ID)';
        nameInput.addEventListener('focus', () => nameInput.select());
        nameInput.addEventListener('change', () => {
            const newName = nameInput.value.trim();
            this.stateManager.updateNodeParameters(node.id, { name: newName || node.id });
        });
        nameInput.addEventListener('keydown', (ev) => {
            if (ev.key === 'Enter') {
                nameInput.blur();
            }
        });

        nameRow.appendChild(nameLabel);
        nameRow.appendChild(nameInput);

        const badgeRow = document.createElement('div');
        badgeRow.className = 'header-badge-row';
        badgeRow.innerHTML = getSolverBadgeHTML(getSolverScope('', node.type));

        header.appendChild(topRow);
        header.appendChild(nameRow);
        if (badgeRow.children.length > 0 || badgeRow.innerHTML.trim().length > 0) {
            header.appendChild(badgeRow);
        }

        return header;
    }

    private createTabNavigation(): HTMLElement {
        const nav = document.createElement('div');
        nav.className = 'property-tab-nav';

        const paramTab = document.createElement('button');
        paramTab.type = 'button';
        paramTab.className = `property-tab-btn ${this.activeTab === 'parameters' ? 'active' : ''}`;
        paramTab.textContent = 'Parameters';
        paramTab.addEventListener('click', (e) => {
            e.preventDefault();
            e.stopPropagation();
            if (this.activeTab !== 'parameters') {
                this.activeTab = 'parameters';
                this.render(true);
            }
        });

        const displayTab = document.createElement('button');
        displayTab.type = 'button';
        displayTab.className = `property-tab-btn ${this.activeTab === 'display' ? 'active' : ''}`;
        displayTab.textContent = 'Display';
        displayTab.addEventListener('click', (e) => {
            e.preventDefault();
            e.stopPropagation();
            if (this.activeTab !== 'display') {
                this.activeTab = 'display';
                this.render(true);
            }
        });

        nav.appendChild(paramTab);
        nav.appendChild(displayTab);
        return nav;
    }

    private renderParametersTab(container: HTMLElement, node: Node): void {
        const selectedSliceIdx = this.stateManager.getSelectedSliceIndex();
        const slices = this.getSlicesForNode(node);
        if (selectedSliceIdx !== null && (node.type === 'Telemetry3DViewport' || isDomainMesh3DNode(node.type)) && (slices.length > 0 || node.parameters.slices)) {
            this.renderSingleSliceInspector(container, node, selectedSliceIdx);
            return;
        }

        const selectedFEMEntity = this.stateManager.getSelectedFEMEntity();
        if (selectedFEMEntity && ['FEMDomain3D', 'FEMObject3D', 'LSDynaImporter3D', 'FEMFSICoupler3D', 'FEMBeam3D', 'FEMRebar3D'].includes(node.type)) {
            this.renderFEMEntityInspector(container, node, selectedFEMEntity);
            return;
        }

        const selectedGaugeIdx = this.stateManager.getSelectedGaugeIndex();

        const state = this.stateManager.getCurrentState();
        const entityStatsHtml = getEntityStatsHTML(node, state ?? undefined);
        if (entityStatsHtml) {
            const statsBox = document.createElement('div');
            statsBox.className = 'property-entity-stats-card';
            statsBox.innerHTML = entityStatsHtml;
            container.appendChild(statsBox);
        }

        if (node.type === 'Telemetry3DViewport' || isDomainMesh3DNode(node.type)) {
            if (node.parameters.slices && node.parameters.slices.length > 0) {
                this.renderSlicesOverviewSection(container, node);
            }
        }

        if (node.type === 'VirtualGauges') {
            this.renderVirtualGaugesSection(container, node, selectedGaugeIdx);
        }

        if (node.type === 'PrimitiveGeometry3D') {
            this.renderPrimitiveGeometrySection(container, node);
        }

        const connAccordion = this.createConnectionAccordion(node, state);
        if (connAccordion) {
            container.appendChild(connAccordion);
        }

        const groups = this.groupParameters(node);

        for (const group of groups) {
            const accordion = this.createAccordion(group.id, group.title, group.params, node);
            container.appendChild(accordion);
        }
    }

    private renderFEMEntityInspector(
        container: HTMLElement,
        node: Node,
        entity: { type: 'part' | 'set' | 'bc' | 'contact'; id: number | string }
    ): void {
        const model = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
        if (!model) return;
        const femSetup = syncModelFEMSetup(model, getLSDynaDeckMeta);

        const persistFEMSetup = () => {
            const state = this.stateManager.getCurrentState();
            const setupCopy = JSON.parse(JSON.stringify(femSetup)) as FEMSetupConfig;
            const targets = model.nodes.filter(n =>
                n.type === 'FEMDomain3D' || n.type === 'FEMFSICoupler3D' || n.type === 'LSDynaImporter3D' || n.id === node.id
            );
            for (const tNode of targets) {
                tNode.parameters.fem_setup = JSON.parse(JSON.stringify(setupCopy));
                if (state) {
                    const sNode = state.nodes.find(sn => sn.id === tNode.id);
                    if (sNode) sNode.parameters.fem_setup = JSON.parse(JSON.stringify(setupCopy));
                }
            }
            for (const part of setupCopy.parts) {
                if (!part.node_id) continue;
                const cNode = model.nodes.find(n => n.id === part.node_id);
                if (!cNode) continue;
                const matDef = setupCopy.materials.find(m =>
                    m.node_id === part.material_assignment ||
                    `DECK_MAT_${m.mat_id}` === part.material_assignment ||
                    String(m.mat_id) === String(part.material_assignment)
                );
                const isRebar = part.section_type === 'Beam3D' || part.section_type === 'Truss1D';
                const updates: Record<string, any> = {};
                if (cNode.type === 'LSDynaImporter3D') {
                    if (isRebar) {
                        if (matDef?.node_id) updates.rebar_material = matDef.node_id;
                        if (part.section_properties?.diameter !== undefined) updates.rebar_diameter = part.section_properties.diameter;
                        updates.showBeams = part.visible !== false && !part.suppressed;
                        updates.showRebar = part.visible !== false && !part.suppressed;
                    } else {
                        if (matDef?.node_id) updates.material = matDef.node_id;
                        updates.showFEMMesh = part.visible !== false && !part.suppressed;
                    }
                } else {
                    syncFEMPartAndNodeParams(part, updates, true, cNode.type);
                    if (matDef?.node_id) updates.material = matDef.node_id;
                }
                Object.assign(cNode.parameters, updates);
                if (state) {
                    const sNode = state.nodes.find(sn => sn.id === cNode.id);
                    if (sNode) Object.assign(sNode.parameters, updates);
                }
            }
            this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
            if (state) this.stateManager.pushState(state);
            this.render(true);
        };

        // Top Breadcrumb & Preprocessor Button Bar
        const topNav = document.createElement('div');
        topNav.className = 'property-slice-pills';
        topNav.style.display = 'flex';
        topNav.style.justifyContent = 'space-between';
        topNav.style.alignItems = 'center';
        topNav.style.gap = '6px';
        topNav.style.marginBottom = '8px';

        const backBtn = document.createElement('button');
        backBtn.className = 'property-back-btn';
        backBtn.innerHTML = `<span>⬅</span> <span>${node.parameters.name || node.type} Properties</span>`;
        backBtn.addEventListener('click', () => {
            this.stateManager.setSelectedFEMEntity(null);
            this.render(true);
        });
        topNav.appendChild(backBtn);

        const modalBtn = document.createElement('button');
        modalBtn.className = 'property-slice-pill active';
        modalBtn.innerHTML = `<span>⚙️ 3D Preprocessor</span>`;
        modalBtn.title = 'Open interactive 3-pane FEM Preprocessor & Assembly Setup Modal';
        modalBtn.addEventListener('click', () => {
            new FEMSetupModal(this.stateManager, node, model, () => this.render(true));
        });
        topNav.appendChild(modalBtn);
        container.appendChild(topNav);

        const card = document.createElement('div');
        card.className = 'property-accordion';
        card.style.padding = '10px';
        card.style.display = 'flex';
        card.style.flexDirection = 'column';
        card.style.gap = '8px';

        const addRow = (labelTxt: string, inputEl: HTMLElement) => {
            const r = document.createElement('div');
            r.style.display = 'grid';
            r.style.gridTemplateColumns = '120px 1fr';
            r.style.alignItems = 'center';
            r.style.gap = '8px';
            const lbl = document.createElement('label');
            lbl.style.fontSize = '11px';
            lbl.style.color = '#94a3b8';
            lbl.style.fontWeight = '600';
            lbl.textContent = labelTxt;
            r.appendChild(lbl);
            r.appendChild(inputEl);
            card.appendChild(r);
        };

        const makeInput = (type: string, val: string | number, onChange: (v: string) => void) => {
            const inp = document.createElement('input');
            inp.type = type;
            inp.className = 'property-input';
            inp.style.width = '100%';
            inp.value = String(val);
            if (type === 'number') inp.step = 'any';
            inp.addEventListener('change', () => onChange(inp.value));
            return inp;
        };

        const makeSelect = (options: { value: string; label: string }[], current: string, onChange: (v: string) => void) => {
            const sel = document.createElement('select');
            sel.className = 'property-select';
            sel.style.width = '100%';
            for (const o of options) {
                const opt = document.createElement('option');
                opt.value = o.value;
                opt.textContent = o.label;
                if (o.value === current) opt.selected = true;
                sel.appendChild(opt);
            }
            sel.addEventListener('change', () => onChange(sel.value));
            return sel;
        };

        if (entity.type === 'part') {
            const part = femSetup.parts.find(p => Number(p.part_id) === Number(entity.id));
            if (!part) {
                this.stateManager.setSelectedFEMEntity(null);
                return;
            }
            const title = document.createElement('div');
            title.style.fontWeight = '700';
            title.style.fontSize = '12px';
            title.style.color = '#38bdf8';
            title.style.marginBottom = '4px';
            title.textContent = `🧱 Part P${part.part_id}: ${part.name} (${(part.num_elements || 0).toLocaleString()} elems)`;
            card.appendChild(title);

            addRow('Part Name', makeInput('text', part.name, v => { part.name = v.trim() || part.name; persistFEMSetup(); }));
            addRow('Section Type', makeSelect([
                { value: 'SolidHex8', label: 'SolidHex8 (1-pt Reduced / Domain Default)' },
                { value: 'SolidHex8_SRI', label: 'SolidHex8_SRI (Selective Reduced 2x2x2)' },
                { value: 'SolidHex8_Full', label: 'SolidHex8_Full (Full 2x2x2 Gauss)' },
                { value: 'SolidTet4', label: 'SolidTet4 (4-Node P1 Tetrahedron)' },
                { value: 'SolidTet4_ANP', label: 'SolidTet4_ANP (Avg Nodal Pressure)' },
                { value: 'Beam3D', label: 'Beam3D (Hughes-Liu 3D Beam / Rebar)' },
                { value: 'Truss1D', label: 'Truss1D (Axial Cable / Tie Rod)' }
            ], part.section_type, v => {
                part.section_type = v as FEMSectionType;
                part.element_topology = sectionTypeToTopology(v);
                persistFEMSetup();
            }));

            addRow('Material', makeSelect(
                femSetup.materials.map(m => ({
                    value: m.node_id || `DECK_MAT_${m.mat_id}`,
                    label: `M${m.mat_id}: ${m.name} (${m.model_type})`
                })),
                part.material_assignment,
                v => {
                    part.material_assignment = v;
                    femSetup.material_assignments[part.part_id] = v;
                    persistFEMSetup();
                }
            ));

            const isBeamPart = part.section_type === 'Beam3D' || part.section_type === 'Truss1D';
            if (isBeamPart || part.section_type === 'Shell4') {
                const thickLabel = isBeamPart ? 'Bar Diameter (m)' : 'Shell Thickness (m)';
                const curDim = isBeamPart ? (part.section_properties?.diameter ?? 0.012) : (part.section_properties?.thickness ?? 0.02);
                addRow(thickLabel, makeInput('number', curDim, v => {
                    if (!part.section_properties) part.section_properties = {};
                    const num = parseFloat(v) || 0.01;
                    if (isBeamPart) part.section_properties.diameter = num;
                    else part.section_properties.thickness = num;
                    persistFEMSetup();
                }));
            }
            if (part.section_type === 'SolidHex8') {
                const curHgModel = normalizeFEMHourglassModel(
                    part.section_properties?.hourglass_model ?? part.section_properties?.hourglass_type
                );
                addRow('Hourglass Model', makeSelect([
                    { value: 'Inherit', label: 'Inherit Domain Default' },
                    { value: 'FlanaganBelytschkoViscous', label: 'Flanagan-Belytschko Viscous' },
                    { value: 'FlanaganBelytschkoStiffness', label: 'Flanagan-Belytschko Stiffness' },
                    { value: 'KosloffFrazier', label: 'Kosloff-Frazier (Hex8 Only)' }
                ], curHgModel, v => {
                    if (!part.section_properties) part.section_properties = {};
                    part.section_properties.hourglass_model = normalizeFEMHourglassModel(v);
                    delete part.section_properties.hourglass_type;
                    persistFEMSetup();
                }));
                addRow('Hourglass Coeff', makeInput('number', part.section_properties?.hourglass_coeff ?? '', v => {
                    if (!part.section_properties) part.section_properties = {};
                    const trimmed = v.trim();
                    part.section_properties.hourglass_coeff = trimmed === '' ? undefined : (parseFloat(trimmed) || 0.10);
                    persistFEMSetup();
                }));
            }
            addRow('Override Failure Strain', makeInput('number', part.erosion_override?.failure_strain ?? '', v => {
                if (!part.erosion_override) part.erosion_override = {};
                const trimmed = v.trim();
                part.erosion_override.failure_strain = trimmed === '' ? undefined : parseFloat(trimmed);
                persistFEMSetup();
            }));
            addRow('Override Tensile Stress (Pa)', makeInput('number', part.erosion_override?.tensile_failure_stress ?? '', v => {
                if (!part.erosion_override) part.erosion_override = {};
                const trimmed = v.trim();
                part.erosion_override.tensile_failure_stress = trimmed === '' ? undefined : parseFloat(trimmed);
                persistFEMSetup();
            }));

            const velWrap = document.createElement('div');
            velWrap.style.display = 'grid';
            velWrap.style.gridTemplateColumns = '1fr 1fr 1fr';
            velWrap.style.gap = '4px';
            ['Vx', 'Vy', 'Vz'].forEach((lbl, i) => {
                const inp = makeInput('number', part.initial_velocity?.[i] ?? 0, v => {
                    if (!part.initial_velocity) part.initial_velocity = [0, 0, 0];
                    part.initial_velocity[i] = parseFloat(v) || 0;
                    persistFEMSetup();
                });
                inp.title = `Initial ${lbl} (m/s)`;
                velWrap.appendChild(inp);
            });
            addRow('Init Velocity (m/s)', velWrap);

            const suppChk = document.createElement('input');
            suppChk.type = 'checkbox';
            suppChk.checked = !!part.suppressed;
            suppChk.addEventListener('change', () => {
                part.suppressed = suppChk.checked;
                persistFEMSetup();
            });
            addRow('Suppress Part', suppChk);
        } else if (entity.type === 'set') {
            const s = femSetup.sets.find(item => Number(item.set_id) === Number(entity.id));
            if (!s) {
                this.stateManager.setSelectedFEMEntity(null);
                return;
            }
            const title = document.createElement('div');
            title.style.fontWeight = '700';
            title.style.fontSize = '12px';
            title.style.color = '#a78bfa';
            title.style.marginBottom = '4px';
            title.textContent = `📍 Set S${s.set_id}: ${s.name}`;
            card.appendChild(title);

            addRow('Set Name', makeInput('text', s.name, v => { s.name = v.trim() || s.name; persistFEMSetup(); }));
            addRow('Set Type', makeSelect([
                { value: 'NODE', label: 'NODE (Nodal Group)' },
                { value: 'SOLID', label: 'SOLID (Element Group)' },
                { value: 'PART', label: 'PART (Part Group)' }
            ], s.set_type, v => { s.set_type = v as any; persistFEMSetup(); }));

            addRow('Selection Rule', makeSelect([
                { value: 'user_plane', label: 'Geometric Plane (X / Y / Z = const ± tol)' },
                { value: 'user_box', label: 'Coordinate Bounding Box [xmin..xmax]' },
                { value: 'user_cylinder', label: 'Cylindrical Radial Zone (R_min..R_max)' },
                { value: 'user_part', label: 'All Nodes/Elements of a Part ID' },
                { value: 'deck', label: 'Explicit Deck ID List (*SET_NODE_LIST)' }
            ], s.source, v => {
                s.source = v as any;
                if (v === 'user_plane' && !s.filter_params?.plane) s.filter_params = { ...s.filter_params, plane: 'z_min', plane_coord: 0.0, tolerance: 0.005 };
                if (v === 'user_box' && !s.filter_params?.box) s.filter_params = { ...s.filter_params, box: [-1, 1, -1, 1, -0.05, 0.05] };
                if (v === 'user_cylinder' && !s.filter_params?.cylinder) s.filter_params = { ...s.filter_params, cylinder: { cx: 0, cy: 0, zmin: -10, zmax: 10, r_min: 0, r_max: 0.25 } };
                if (v === 'user_part' && !s.filter_part_id) s.filter_part_id = femSetup.parts[0]?.part_id || 1;
                persistFEMSetup();
            }));

            if (s.source === 'user_plane') {
                const curPlane = s.filter_params?.plane || 'z_min';
                const curCoord = s.filter_params?.plane_coord ?? 0.0;
                const curTol = s.filter_params?.tolerance ?? 0.005;
                addRow('Plane Preset', makeSelect([
                    { value: 'z_min', label: 'Z Min (Bottom Plane)' },
                    { value: 'z_max', label: 'Z Max (Top Plane)' },
                    { value: 'x_min', label: 'X Min (Left/Front Plane)' },
                    { value: 'x_max', label: 'X Max (Right/Back Plane)' },
                    { value: 'y_min', label: 'Y Min (Near Plane)' },
                    { value: 'y_max', label: 'Y Max (Far Plane)' }
                ], curPlane, v => {
                    s.filter_params = { ...s.filter_params, plane: v as any, plane_coord: curCoord, tolerance: curTol };
                    persistFEMSetup();
                }));
                addRow('Coordinate (m)', makeInput('number', curCoord, v => {
                    s.filter_params = { ...s.filter_params, plane: curPlane, plane_coord: parseFloat(v) || 0, tolerance: curTol };
                    persistFEMSetup();
                }));
                addRow('Tolerance (m)', makeInput('number', curTol, v => {
                    s.filter_params = { ...s.filter_params, plane: curPlane, plane_coord: curCoord, tolerance: Math.max(1e-6, parseFloat(v) || 0.005) };
                    persistFEMSetup();
                }));
            } else if (s.source === 'user_box') {
                const bx: [number, number, number, number, number, number] = Array.isArray(s.filter_params?.box) && s.filter_params!.box!.length >= 6
                    ? [...s.filter_params!.box!] as [number, number, number, number, number, number]
                    : [-1, 1, -1, 1, -0.1, 0.1];
                const boxLabels = ['XMIN', 'XMAX', 'YMIN', 'YMAX', 'ZMIN', 'ZMAX'];
                boxLabels.forEach((lbl, idx) => {
                    addRow(`${lbl} (m)`, makeInput('number', bx[idx], v => {
                        bx[idx] = parseFloat(v) || 0;
                        s.filter_params = { ...s.filter_params, box: [...bx] as [number, number, number, number, number, number] };
                        persistFEMSetup();
                    }));
                });
            } else if (s.source === 'user_cylinder') {
                const cy = s.filter_params?.cylinder || { cx: 0, cy: 0, zmin: -10, zmax: 10, r_min: 0, r_max: 0.25 };
                addRow('Center X (m)', makeInput('number', cy.cx, v => {
                    cy.cx = parseFloat(v) || 0;
                    s.filter_params = { ...s.filter_params, cylinder: { ...cy } };
                    persistFEMSetup();
                }));
                addRow('Center Y (m)', makeInput('number', cy.cy, v => {
                    cy.cy = parseFloat(v) || 0;
                    s.filter_params = { ...s.filter_params, cylinder: { ...cy } };
                    persistFEMSetup();
                }));
                addRow('Outer Radius (m)', makeInput('number', cy.r_max, v => {
                    cy.r_max = Math.max(0, parseFloat(v) || 0.25);
                    s.filter_params = { ...s.filter_params, cylinder: { ...cy } };
                    persistFEMSetup();
                }));
            } else if (s.source === 'user_part') {
                addRow('Target Part', makeSelect(
                    femSetup.parts.map(p => ({ value: String(p.part_id), label: `P${p.part_id}: ${p.name}` })),
                    String(s.filter_part_id || femSetup.parts[0]?.part_id || 1),
                    v => { s.filter_part_id = parseInt(v, 10); persistFEMSetup(); }
                ));
            }
        } else if (entity.type === 'bc') {
            const bc = femSetup.boundary_conditions.find(item => String(item.id) === String(entity.id));
            if (!bc) {
                this.stateManager.setSelectedFEMEntity(null);
                return;
            }
            const title = document.createElement('div');
            title.style.fontWeight = '700';
            title.style.fontSize = '12px';
            title.style.color = '#f59e0b';
            title.style.marginBottom = '4px';
            title.textContent = `🔒 Boundary Condition: ${bc.name}`;
            card.appendChild(title);

            addRow('BC Name', makeInput('text', bc.name, v => { bc.name = v.trim() || bc.name; persistFEMSetup(); }));
            addRow('BC Type', makeSelect([
                { value: 'SPC', label: 'SPC (Single Point Constraint Fixity)' },
                { value: 'INITIAL_VELOCITY', label: 'INITIAL_VELOCITY (t=0 Velocity Vector)' },
                { value: 'PRESCRIBED_VELOCITY', label: 'PRESCRIBED_VELOCITY (Driven Motion)' },
                { value: 'NON_REFLECTING', label: 'NON_REFLECTING (Lysmer-Kuhlemeyer Impedance)' }
            ], bc.bc_type, v => { bc.bc_type = v as any; persistFEMSetup(); }));

            addRow('Target Scope', makeSelect([
                { value: 'NODE_SET', label: 'Node Set' },
                { value: 'PART', label: 'Entire Part' }
            ], bc.target_type, v => {
                bc.target_type = v as any;
                bc.target_id = v === 'PART' ? (femSetup.parts[0]?.part_id || 1) : (femSetup.sets[0]?.set_id || 1);
                persistFEMSetup();
            }));

            if (bc.target_type === 'PART') {
                addRow('Target Part', makeSelect(
                    femSetup.parts.map(p => ({ value: String(p.part_id), label: `P${p.part_id}: ${p.name}` })),
                    String(bc.target_id),
                    v => { bc.target_id = parseInt(v, 10); persistFEMSetup(); }
                ));
            } else {
                addRow('Target Node Set', makeSelect(
                    femSetup.sets.map(s => ({ value: String(s.set_id), label: `S${s.set_id}: ${s.name}` })),
                    String(bc.target_id),
                    v => { bc.target_id = parseInt(v, 10); persistFEMSetup(); }
                ));
            }

            if (bc.bc_type === 'SPC') {
                const dofWrap = document.createElement('div');
                dofWrap.style.display = 'grid';
                dofWrap.style.gridTemplateColumns = 'repeat(3, 1fr)';
                dofWrap.style.gap = '4px';
                const dofNames = ['TX', 'TY', 'TZ', 'RX', 'RY', 'RZ'];
                dofNames.forEach((dName, dIdx) => {
                    const lbl = document.createElement('label');
                    lbl.style.display = 'flex';
                    lbl.style.alignItems = 'center';
                    lbl.style.gap = '4px';
                    lbl.style.fontSize = '11px';
                    const chk = document.createElement('input');
                    chk.type = 'checkbox';
                    chk.checked = Array.isArray(bc.dofs) ? !!bc.dofs[dIdx] : true;
                    chk.addEventListener('change', () => {
                        if (!Array.isArray(bc.dofs)) bc.dofs = [true, true, true, false, false, false];
                        bc.dofs[dIdx] = chk.checked;
                        persistFEMSetup();
                    });
                    lbl.appendChild(chk);
                    lbl.appendChild(document.createTextNode(dName));
                    dofWrap.appendChild(lbl);
                });
                addRow('Locked DOFs', dofWrap);
            } else if (bc.bc_type === 'INITIAL_VELOCITY' || bc.bc_type === 'PRESCRIBED_VELOCITY') {
                const velWrap = document.createElement('div');
                velWrap.style.display = 'grid';
                velWrap.style.gridTemplateColumns = '1fr 1fr 1fr';
                velWrap.style.gap = '4px';
                ['Vx', 'Vy', 'Vz'].forEach((lbl, i) => {
                    const inp = makeInput('number', bc.velocity?.[i] ?? 0, v => {
                        if (!bc.velocity) bc.velocity = [0, 0, 0];
                        bc.velocity[i] = parseFloat(v) || 0;
                        persistFEMSetup();
                    });
                    inp.title = `${lbl} (m/s)`;
                    velWrap.appendChild(inp);
                });
                addRow('Velocity [Vx,Vy,Vz]', velWrap);
            }
        } else if (entity.type === 'contact') {
            const ct = femSetup.contacts.find(item => String(item.id) === String(entity.id));
            if (!ct) {
                this.stateManager.setSelectedFEMEntity(null);
                return;
            }
            const title = document.createElement('div');
            title.style.fontWeight = '700';
            title.style.fontSize = '12px';
            title.style.color = '#34d399';
            title.style.marginBottom = '4px';
            title.textContent = `🤝 Contact / Coupling: ${ct.name}`;
            card.appendChild(title);

            addRow('Interface Name', makeInput('text', ct.name, v => { ct.name = v.trim() || ct.name; persistFEMSetup(); }));
            addRow('Contact Type', makeSelect([
                { value: 'AUTOMATIC_SINGLE_SURFACE', label: 'AUTOMATIC_SINGLE_SURFACE (All-with-All)' },
                { value: 'ERODING_SINGLE_SURFACE', label: 'ERODING_SINGLE_SURFACE (Dynamic Facet Rebuild)' },
                { value: 'SURFACE_TO_SURFACE', label: 'SURFACE_TO_SURFACE (Master-Slave Pair)' },
                { value: 'TIED', label: 'TIED (Kinematic Tie Constraint)' },
                { value: 'EMBEDDED_REBAR', label: 'EMBEDDED_REBAR (1D Rebar in Solid Host)' }
            ], ct.contact_type, v => { ct.contact_type = v as any; persistFEMSetup(); }));

            const partOpts = [{ value: '0', label: '0: All Parts (Global)' }, ...femSetup.parts.map(p => ({ value: String(p.part_id), label: `P${p.part_id}: ${p.name}` }))];
            addRow('Master / Host Part', makeSelect(partOpts, String(ct.master_id ?? 0), v => { ct.master_id = parseInt(v, 10); persistFEMSetup(); }));
            addRow('Slave / Rebar Part', makeSelect(partOpts, String(ct.slave_id ?? 0), v => { ct.slave_id = parseInt(v, 10); persistFEMSetup(); }));
            addRow('Static Friction (μs)', makeInput('number', ct.friction_static, v => { ct.friction_static = parseFloat(v) || 0; persistFEMSetup(); }));
            addRow('Kinetic Friction (μk)', makeInput('number', ct.friction_kinetic, v => { ct.friction_kinetic = parseFloat(v) || 0; persistFEMSetup(); }));
            addRow('Penalty Scale', makeInput('number', ct.penalty_scale, v => { ct.penalty_scale = parseFloat(v) || 0.1; persistFEMSetup(); }));
        }

        container.appendChild(card);
    }

    private renderSingleSliceInspector(container: HTMLElement, node: Node, sliceIdx: number): void {
        const slices: any[] = this.getSlicesForNode(node);
        const targetModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
        const state = this.stateManager.getCurrentState();
        const defaultBounds = resolveSliceDomainBounds('xy', node, state, targetModel);
        const defaultOffset = (defaultBounds.min + defaultBounds.max) / 2.0;
        const slice = slices[sliceIdx] || { axis: 'xy', offset: defaultOffset, enabled: true, colormap: 'rainbow', opacity: 1.0, quantity: 'pressure' };

        // Top Navigation Bar (Breadcrumb & Slice Switcher)
        const topNav = document.createElement('div');
        topNav.className = 'property-slice-pills';

        const parentName = node.parameters.name || node.type;
        const backBtn = document.createElement('button');
        backBtn.className = 'property-back-btn';
        backBtn.innerHTML = `<span>⬅</span> <span>${parentName} Settings</span>`;
        backBtn.title = `Return to parent ${parentName} properties`;
        backBtn.addEventListener('click', () => {
            this.stateManager.setSelectedSliceIndex(null);
            this.render(true);
        });
        topNav.appendChild(backBtn);

        slices.forEach((sl: any, idx: number) => {
            const pill = document.createElement('button');
            pill.className = `property-slice-pill ${idx === sliceIdx ? 'active' : ''}`;
            pill.innerHTML = `<span>${sl.enabled !== false ? '👁' : '🚫'}</span> <span>#${idx} ${getSliceAxisLabel(sl.axis)}</span>`;
            pill.title = `Switch to Slice #${idx}`;
            pill.addEventListener('click', () => {
                this.stateManager.setSelectedSliceIndex(idx);
                (window as any).transportController?.setActiveSliceIndex?.(idx);
                this.render(true);
            });
            topNav.appendChild(pill);
        });

        const addPill = document.createElement('button');
        addPill.className = 'property-slice-pill';
        addPill.innerHTML = '<span>➕ Add</span>';
        addPill.title = 'Add a new orthogonal slice plane';
        addPill.addEventListener('click', () => {
            const updated = [...slices, { axis: 'xy', offset: defaultOffset, enabled: true, colormap: 'rainbow', opacity: 1.0, quantity: 'pressure' }];
            this.stateManager.updateNodeParametersInPlace(node.id, { slices: updated });
            (window as any).transportController?.onSliceConfigChange?.(updated);
            this.stateManager.setSelectedSliceIndex(updated.length - 1);
            this.render(true);
        });
        topNav.appendChild(addPill);

        container.appendChild(topNav);

        const updateSlice = (changes: Partial<typeof slice>) => {
            const updatedSlice = { ...slice, ...changes };
            const updatedSlices = [...slices];
            updatedSlices[sliceIdx] = updatedSlice;
            this.stateManager.updateNodeParametersInPlace(node.id, { slices: updatedSlices });
            const activeModel = this.stateManager.getActiveModel();
            const vpNode = activeModel?.nodes.find(n => n.type === 'Telemetry3DViewport');
            if (vpNode && vpNode.id !== node.id) {
                this.stateManager.updateNodeParametersInPlace(vpNode.id, { slices: updatedSlices });
            }
            const domainNode = activeModel?.nodes.find(n => isDomainMesh3DNode(n.type) || n.type === 'DomainMesh');
            if (domainNode && domainNode.id !== node.id) {
                this.stateManager.updateNodeParametersInPlace(domainNode.id, { slices: updatedSlices });
            }
            (window as any).transportController?.onSliceConfigChange?.(updatedSlices);
        };

        const createSliceAccordion = (secId: string, secTitle: string, buildTableFn: () => HTMLElement) => {
            const fullId = `slice_${node.id}_${sliceIdx}_${secId}`;
            const isCollapsed = this.collapsedAccordions.has(fullId);
            const acc = document.createElement('div');
            acc.className = `property-accordion ${isCollapsed ? 'collapsed' : 'open'}`;
            const hdr = document.createElement('div');
            hdr.className = 'accordion-header';
            hdr.innerHTML = `<span class="accordion-caret">${isCollapsed ? '▶' : '▼'}</span><span class="accordion-title">${secTitle}</span>`;
            hdr.addEventListener('click', () => {
                if (this.collapsedAccordions.has(fullId)) {
                    this.collapsedAccordions.delete(fullId);
                } else {
                    this.collapsedAccordions.add(fullId);
                }
                this.render(true);
            });
            acc.appendChild(hdr);
            if (!isCollapsed) {
                const cnt = document.createElement('div');
                cnt.className = 'accordion-content';
                cnt.appendChild(buildTableFn());
                acc.appendChild(cnt);
            }
            return acc;
        };

        // Accordion 1: Geometry & Plane Orientation
        container.appendChild(createSliceAccordion('geometry', 'Plane Geometry & Orientation', () => {
            const geomTable = document.createElement('table');
            geomTable.className = 'property-table';

            // Enabled
            geomTable.appendChild(this.createTableRow('Active / Enabled', this.createCheckbox(slice.enabled !== false, (val) => {
                updateSlice({ enabled: val });
                this.render(true);
            })));

            // Normal Axis
            const axisOptions = [
                { value: 'yz', label: 'X-Normal' },
                { value: 'xz', label: 'Y-Normal' },
                { value: 'xy', label: 'Z-Normal' }
            ];
            geomTable.appendChild(this.createTableRow('Normal Axis', this.createDropdown(axisOptions, slice.axis || 'xy', (val) => {
                const newBounds = resolveSliceDomainBounds(val, node, state, targetModel);
                const curOffset = slice.offset !== undefined ? Number(slice.offset) : (newBounds.min + newBounds.max) / 2.0;
                const newOffset = (curOffset >= newBounds.min && curOffset <= newBounds.max)
                    ? curOffset
                    : (newBounds.min + newBounds.max) / 2.0;
                updateSlice({ axis: val, offset: newOffset });
                this.render(true);
            })));

            // Offset Position (Precision Float bounded by domain geometry)
            const bounds = resolveSliceDomainBounds(slice.axis || 'xy', node, state, targetModel);
            const offsetVal = slice.offset !== undefined ? Number(slice.offset) : ((bounds.min + bounds.max) / 2.0);
            geomTable.appendChild(this.createTableRow('Offset Position [m]', this.createPrecisionFloatInput(offsetVal, bounds.min, bounds.max, bounds.step, (val) => {
                updateSlice({ offset: val });
            })));

            // Invert Normal
            geomTable.appendChild(this.createTableRow('Invert Normal', this.createCheckbox(slice.invert_normal === true, (val) => {
                updateSlice({ invert_normal: val });
            })));

            return geomTable;
        }));

        // Accordion 2: Scalar Field & Colormapping
        container.appendChild(createSliceAccordion('field', 'Scalar Field & Colormapping', () => {
            const fieldTable = document.createElement('table');
            fieldTable.className = 'property-table';

            // Quantity
            const quantities = ['pressure', 'density', 'velocity', 'energy', 'species1', 'species2', 'species3', 'peak_overpressure', 'peak_impulse', 'temperature', 'afterburn_rate', 'fuel_density', 'vonMises', 'plastic_strain', 'damage'];
            const curQty = canonicalizeQuantity(slice.quantity || slice.quantities?.[0] || 'pressure');
            fieldTable.appendChild(this.createTableRow('Field Quantity', this.createDropdown(quantities, curQty, (val) => {
                const cVal = canonicalizeQuantity(val);
                updateSlice({ quantity: cVal, quantities: [cVal] });
            })));

            // Colormap
            const colormaps = ['rainbow', 'rainbow-blended-white', 'plasma', 'turbo', 'viridis', 'inferno', 'coolwarm', 'magma', 'jet'];
            fieldTable.appendChild(this.createTableRow('Colormap Palette', this.createDropdown(colormaps, slice.colormap || 'rainbow', (val) => {
                updateSlice({ colormap: val });
            })));

            // Opacity
            const opVal = slice.opacity !== undefined ? Number(slice.opacity) : 1.0;
            fieldTable.appendChild(this.createTableRow('Opacity', this.createSlider(0.0, 1.0, 0.05, opVal, (val) => {
                updateSlice({ opacity: val });
            })));

            return fieldTable;
        }));

        // Accordion 3: Range & Scale Clamping
        container.appendChild(createSliceAccordion('range', 'Range Clamping & Scale', () => {
            const rangeTable = document.createElement('table');
            rangeTable.className = 'property-table';

            // Auto Dynamic Range
            const autoRange = slice.auto_range !== false;
            rangeTable.appendChild(this.createTableRow('Auto Dynamic Range', this.createCheckbox(autoRange, (val) => {
                updateSlice({ auto_range: val });
                this.render(true);
            })));

            // Clamping Min Value
            rangeTable.appendChild(this.createTableRow('Min Value (Pa / m/s)', this.createNumberInput(slice.min_val !== undefined ? Number(slice.min_val) : 0, (val) => {
                updateSlice({ min_val: val });
            })));

            // Clamping Max Value
            rangeTable.appendChild(this.createTableRow('Max Value (Pa / m/s)', this.createNumberInput(slice.max_val !== undefined ? Number(slice.max_val) : 1000000, (val) => {
                updateSlice({ max_val: val });
            })));

            // Logarithmic Scale
            rangeTable.appendChild(this.createTableRow('Logarithmic Scale', this.createCheckbox(slice.log_scale === true, (val) => {
                updateSlice({ log_scale: val });
            })));

            return rangeTable;
        }));

        // Accordion 4: Contours & Overlays
        container.appendChild(createSliceAccordion('contours', 'Isocontour Lines & Vector Overlays', () => {
            const contourTable = document.createElement('table');
            contourTable.className = 'property-table';

            // Show Contours
            contourTable.appendChild(this.createTableRow('Show Isocontours', this.createCheckbox(slice.show_contours === true, (val) => {
                updateSlice({ show_contours: val });
            })));

            // Contour Levels
            const levels = slice.contour_levels !== undefined ? Number(slice.contour_levels) : 0;
            contourTable.appendChild(this.createTableRow('Contour Levels', this.createSlider(0, 32, 1, levels, (val) => {
                updateSlice({ contour_levels: val, smooth_contours: val <= 1 });
            })));

            // Smooth Contours
            const isSmooth = slice.smooth_contours !== false && levels <= 1;
            contourTable.appendChild(this.createTableRow('Smooth Contours', this.createCheckbox(isSmooth, (val) => {
                updateSlice({ smooth_contours: val, contour_levels: val ? 0 : (levels > 1 ? levels : 10) });
            })));

            // Show Vectors
            contourTable.appendChild(this.createTableRow('Show Vector Glyphs', this.createCheckbox(slice.show_vectors === true, (val) => {
                updateSlice({ show_vectors: val });
            })));

            return contourTable;
        }));

        // Action Toolbar
        const actionsRow = document.createElement('div');
        actionsRow.className = 'property-actions-row';

        const addBtn = document.createElement('button');
        addBtn.className = 'property-action-btn primary';
        addBtn.innerHTML = '<span>➕ Add Slice</span>';
        addBtn.addEventListener('click', () => {
            const updated = [...slices, { axis: 'xy', offset: defaultOffset, enabled: true, colormap: 'rainbow', opacity: 1.0, quantity: 'pressure' }];
            this.stateManager.updateNodeParametersInPlace(node.id, { slices: updated });
            (window as any).transportController?.onSliceConfigChange?.(updated);
            this.stateManager.setSelectedSliceIndex(updated.length - 1);
            this.render(true);
        });

        const dupBtn = document.createElement('button');
        dupBtn.className = 'property-action-btn';
        dupBtn.innerHTML = '<span>📑 Duplicate</span>';
        dupBtn.addEventListener('click', () => {
            const clone = JSON.parse(JSON.stringify(slice));
            const updated = [...slices, clone];
            this.stateManager.updateNodeParametersInPlace(node.id, { slices: updated });
            (window as any).transportController?.onSliceConfigChange?.(updated);
            this.stateManager.setSelectedSliceIndex(updated.length - 1);
            this.render(true);
        });

        const delBtn = document.createElement('button');
        delBtn.className = 'property-action-btn danger';
        delBtn.innerHTML = '<span>🗑 Delete Slice</span>';
        delBtn.disabled = slices.length === 0;
        delBtn.addEventListener('click', () => {
            const updated = [...slices];
            updated.splice(sliceIdx, 1);
            this.stateManager.updateNodeParametersInPlace(node.id, { slices: updated });
            (window as any).transportController?.onSliceConfigChange?.(updated);
            this.stateManager.setSelectedSliceIndex(slices.length > 1 ? Math.max(0, sliceIdx - 1) : null);
            this.render(true);
        });

        actionsRow.appendChild(addBtn);
        actionsRow.appendChild(dupBtn);
        actionsRow.appendChild(delBtn);
        container.appendChild(actionsRow);
    }

    private renderVirtualGaugesSection(container: HTMLElement, node: Node, selectedGaugeIdx: number | null): void {
        const targetModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
        const gauges: any[] = node.parameters.gauges || [];

        let is3D = true;
        let is1D = false;
        if (targetModel) {
            if (targetModel.nodes.some(n => isDomainMesh3DNode(n.type) || n.type === 'CFDSolver3D')) {
                is3D = true;
            } else if (targetModel.nodes.some(n => isDomainMesh2DNode(n.type) || n.type === 'CFDSolver2D' || n.type === 'MPMDomain2D')) {
                is3D = false;
            } else if (targetModel.nodes.some(n => n.type === 'DomainMesh' || n.type === 'CFDSolver')) {
                is3D = false;
                is1D = true;
            }
        }

        let xMin = -1.0, xMax = 1.0, yMin = -1.0, yMax = 1.0, zMin = -1.0, zMax = 1.0;
        let rMin = 0.0, rMax = 1.0;
        const meshNode3D = targetModel?.nodes.find(n => isDomainMesh3DNode(n.type));
        if (meshNode3D) {
            xMin = Number(meshNode3D.parameters.xmin ?? -1.0);
            xMax = Number(meshNode3D.parameters.xmax ?? 1.0);
            yMin = Number(meshNode3D.parameters.ymin ?? -1.0);
            yMax = Number(meshNode3D.parameters.ymax ?? 1.0);
            zMin = Number(meshNode3D.parameters.zmin ?? -1.0);
            zMax = Number(meshNode3D.parameters.zmax ?? 1.0);
        }
        const meshNode2D = targetModel?.nodes.find(n => isDomainMesh2DNode(n.type));
        if (meshNode2D) {
            rMin = Number(meshNode2D.parameters.min_r ?? meshNode2D.parameters.rmin ?? 0.0);
            rMax = Number(meshNode2D.parameters.max_r ?? meshNode2D.parameters.rmax ?? meshNode2D.parameters.r_max ?? 1.0);
            zMin = Number(meshNode2D.parameters.min_z ?? meshNode2D.parameters.zmin ?? meshNode2D.parameters.z_min ?? 0.0);
            zMax = Number(meshNode2D.parameters.max_z ?? meshNode2D.parameters.zmax ?? 1.0);
        }
        const meshNode1D = targetModel?.nodes.find(n => n.type === 'DomainMesh');
        if (meshNode1D) {
            rMin = 0.0;
            rMax = Number(meshNode1D.parameters.domain_radius ?? 1.0);
        }

        const sectionBox = document.createElement('div');
        sectionBox.className = 'property-gauge-array-card';

        // 1. Header with probe count & active plotted count
        const header = document.createElement('div');
        header.className = 'property-gauge-header';

        const activeCount = gauges.filter(g => g.plot !== false && g.active !== false).length;
        header.innerHTML = `
            <div class="property-gauge-header-title">
                <span style="font-size: 14px;">⏱️</span>
                <strong>Virtual Gauge Array</strong>
                <span class="property-gauge-badge">${gauges.length} probes</span>
                <span class="property-gauge-badge active">${activeCount} active</span>
            </div>
        `;
        sectionBox.appendChild(header);

        // 2. Toolbar: Search Filter & Action Buttons
        const toolbar = document.createElement('div');
        toolbar.className = 'property-gauge-toolbar';

        const searchInput = document.createElement('input');
        searchInput.type = 'text';
        searchInput.className = 'property-gauge-search';
        searchInput.placeholder = '🔍 Filter probes...';
        searchInput.value = this.gaugeSearchQuery || '';
        searchInput.addEventListener('focus', () => searchInput.select());
        toolbar.appendChild(searchInput);

        const btnGroup = document.createElement('div');
        btnGroup.className = 'property-gauge-actions';

        const addBtn = document.createElement('button');
        addBtn.className = 'property-action-btn primary';
        addBtn.innerHTML = '<span>➕</span> <span>Add</span>';
        addBtn.title = 'Add new virtual gauge probe at domain center';
        addBtn.onclick = () => {
            const nextIdx = gauges.length + 1;
            const newG = is3D ? {
                id: `G${nextIdx}`,
                name: `Gauge ${nextIdx}`,
                x: (xMin + xMax) / 2.0,
                y: (yMin + yMax) / 2.0,
                z: (zMin + zMax) / 2.0,
                plot: true,
                active: true
            } : (is1D ? {
                id: `G${nextIdx}`,
                name: `Gauge ${nextIdx}`,
                r: (rMin + rMax) / 2.0,
                x: (rMin + rMax) / 2.0,
                plot: true,
                active: true
            } : {
                id: `G${nextIdx}`,
                name: `Gauge ${nextIdx}`,
                r: (rMin + rMax) / 2.0,
                z: (zMin + zMax) / 2.0,
                plot: true,
                active: true
            });
            const updated = [...gauges, newG];
            this.stateManager.updateNodeParameters(node.id, { gauges: updated });
            if (targetModel) this.stateManager.setModelStatus(targetModel.id, 'UNINITIALIZED');
            this.stateManager.setSelectedGaugeIndex(updated.length - 1);
            this.render(true);
        };
        btnGroup.appendChild(addBtn);

        const popoutBtn = document.createElement('button');
        popoutBtn.className = 'property-action-btn';
        popoutBtn.innerHTML = '<span>🗗</span> <span>Pop Out Manager...</span>';
        popoutBtn.title = 'Open spacious standalone Gauge Manager popup window';
        popoutBtn.onclick = () => {
            if (targetModel) {
                new GaugeManagerModal(this.stateManager, node, targetModel, selectedGaugeIdx, () => {
                    this.render(true);
                });
            }
        };
        btnGroup.appendChild(popoutBtn);

        toolbar.appendChild(btnGroup);
        sectionBox.appendChild(toolbar);

        // 3. Spreadsheet Table
        const tableWrap = document.createElement('div');
        tableWrap.className = 'property-gauge-table-wrap';

        const renderTableBody = (filterQuery: string) => {
            tableWrap.innerHTML = '';
            const query = filterQuery.toLowerCase().trim();

            const indexedGauges = gauges.map((g, idx) => ({ g, idx }));
            const filtered = indexedGauges.filter(({ g, idx }) => {
                if (!query) return true;
                const idStr = String(g.id || '').toLowerCase();
                const nameStr = String(g.name || '').toLowerCase();
                const numStr = `#${idx + 1}`;
                const coordsStr = `${g.x ?? ''} ${g.y ?? ''} ${g.z ?? ''} ${g.r ?? ''}`;
                return idStr.includes(query) || nameStr.includes(query) || numStr.includes(query) || coordsStr.includes(query);
            });

            if (gauges.length === 0) {
                const emptyNotice = document.createElement('div');
                emptyNotice.className = 'property-gauge-empty';
                emptyNotice.innerHTML = `
                    <span>No virtual gauge probes defined on this node.</span>
                    <button class="property-action-btn primary" style="margin-top: 6px;">➕ Add First Probe</button>
                `;
                emptyNotice.querySelector('button')?.addEventListener('click', () => addBtn.click());
                tableWrap.appendChild(emptyNotice);
                return;
            }

            const table = document.createElement('table');
            table.className = 'property-gauge-table';

            const thead = document.createElement('thead');
            thead.innerHTML = `
                <tr>
                    <th style="width: 28px;" title="Plot enabled">Plot</th>
                    <th style="width: 32px;">#</th>
                    <th style="width: 60px;">ID</th>
                    <th>Name</th>
                    ${is3D ? `
                        <th style="width: 48px;">X [m]</th>
                        <th style="width: 48px;">Y [m]</th>
                        <th style="width: 48px;">Z [m]</th>
                    ` : (is1D ? `
                        <th style="width: 75px;">R [m]</th>
                    ` : `
                        <th style="width: 55px;">R [m]</th>
                        <th style="width: 55px;">Z [m]</th>
                    `)}
                    <th style="width: 65px;" title="Peak overpressure">P_max</th>
                    <th style="width: 28px; text-align: right;">Del</th>
                </tr>
            `;
            table.appendChild(thead);

            const tbody = document.createElement('tbody');

            const tData = this.stateManager.telemetryStore.get(node.id)
                || (targetModel ? this.stateManager.telemetryStore.get(`${targetModel.id}-gauges`) : undefined);
            const history = tData?.gauges_history || [];

            filtered.forEach(({ g, idx }) => {
                const tr = document.createElement('tr');
                tr.className = `property-gauge-row ${idx === selectedGaugeIdx ? 'selected' : ''}`;

                // Plot eye toggle
                const tdPlot = document.createElement('td');
                const isPlotted = g.plot !== false && g.active !== false;
                const eyeBtn = document.createElement('button');
                eyeBtn.className = `property-gauge-eye-btn ${isPlotted ? 'active' : 'inactive'}`;
                eyeBtn.innerHTML = isPlotted ? '👁' : '🚫';
                eyeBtn.title = isPlotted ? 'Plotting Enabled' : 'Plotting Disabled';
                eyeBtn.onclick = (e) => {
                    e.stopPropagation();
                    const updatedGauges = [...gauges];
                    updatedGauges[idx] = { ...g, plot: !isPlotted };
                    this.stateManager.updateNodeParametersInPlace(node.id, { gauges: updatedGauges });
                    this.render(true);
                };
                tdPlot.appendChild(eyeBtn);
                tr.appendChild(tdPlot);

                // Index
                const tdIdx = document.createElement('td');
                tdIdx.className = 'mono';
                tdIdx.textContent = `#${idx + 1}`;
                tr.appendChild(tdIdx);

                // ID
                const tdId = document.createElement('td');
                tdId.className = 'mono';
                tdId.textContent = g.id || `G${idx + 1}`;
                tr.appendChild(tdId);

                // Name
                const tdName = document.createElement('td');
                tdName.textContent = g.name || g.id || `Gauge ${idx + 1}`;
                tr.appendChild(tdName);

                // Coordinates
                if (is3D) {
                    const tdX = document.createElement('td');
                    tdX.className = 'mono';
                    tdX.textContent = Number(g.x ?? 0.0).toFixed(2);
                    tr.appendChild(tdX);

                    const tdY = document.createElement('td');
                    tdY.className = 'mono';
                    tdY.textContent = Number(g.y ?? 0.0).toFixed(2);
                    tr.appendChild(tdY);

                    const tdZ = document.createElement('td');
                    tdZ.className = 'mono';
                    tdZ.textContent = Number(g.z ?? 0.0).toFixed(2);
                    tr.appendChild(tdZ);
                } else if (is1D) {
                    const tdR = document.createElement('td');
                    tdR.className = 'mono';
                    tdR.textContent = Number(g.r ?? (g.x ?? 0.0)).toFixed(2);
                    tr.appendChild(tdR);
                } else {
                    const tdR = document.createElement('td');
                    tdR.className = 'mono';
                    tdR.textContent = Number(g.r ?? (g.x ?? 0.0)).toFixed(2);
                    tr.appendChild(tdR);

                    const tdZ = document.createElement('td');
                    tdZ.className = 'mono';
                    tdZ.textContent = Number(g.z ?? 0.0).toFixed(2);
                    tr.appendChild(tdZ);
                }

                // P_max
                const tdPmax = document.createElement('td');
                tdPmax.className = 'mono';
                let pMax = 0.0;
                const gId = g.id || g.name || `G${idx + 1}`;
                const gh = history.find((h: any) => h.id === gId || h.id === String(idx));
                if (gh && gh.channel_values && gh.channel_values[0]) {
                    for (const p of gh.channel_values[0]) {
                        if (p > pMax) pMax = p;
                    }
                }
                if (pMax > 0) {
                    tdPmax.textContent = `${(pMax / 1e3).toFixed(1)}k`;
                    tdPmax.style.color = '#f87171';
                } else {
                    tdPmax.textContent = '—';
                    tdPmax.style.color = '#64748b';
                }
                tr.appendChild(tdPmax);

                // Delete Button
                const tdDel = document.createElement('td');
                tdDel.style.textAlign = 'right';
                const delBtn = document.createElement('button');
                delBtn.className = 'property-gauge-del-btn';
                delBtn.innerHTML = '✖';
                delBtn.title = 'Delete probe';
                delBtn.onclick = (e) => {
                    e.stopPropagation();
                    const updated = gauges.filter((_, i) => i !== idx);
                    this.stateManager.updateNodeParameters(node.id, { gauges: updated });
                    if (targetModel) this.stateManager.setModelStatus(targetModel.id, 'UNINITIALIZED');
                    if (this.stateManager.getSelectedGaugeIndex() === idx) {
                        this.stateManager.setSelectedGaugeIndex(null);
                    }
                    this.render(true);
                };
                tdDel.appendChild(delBtn);
                tr.appendChild(tdDel);

                // Click to Select Row
                tr.onclick = () => {
                    if (selectedGaugeIdx === idx) {
                        this.stateManager.setSelectedGaugeIndex(null);
                    } else {
                        this.stateManager.setSelectedGaugeIndex(idx);
                    }
                    this.render(true);
                };

                tbody.appendChild(tr);
            });

            table.appendChild(tbody);
            tableWrap.appendChild(table);
        };

        searchInput.oninput = () => {
            this.gaugeSearchQuery = searchInput.value;
            renderTableBody(this.gaugeSearchQuery);
        };

        renderTableBody(this.gaugeSearchQuery);
        sectionBox.appendChild(tableWrap);

        // 4. Detail Inspector (Directly Beneath Spreadsheet)
        if (selectedGaugeIdx !== null && gauges[selectedGaugeIdx]) {
            this.renderInlineGaugeInspector(sectionBox, node, selectedGaugeIdx, targetModel, gauges, is3D, is1D, xMin, xMax, yMin, yMax, zMin, zMax, rMin, rMax);
        } else {
            const hint = document.createElement('div');
            hint.className = 'property-gauge-hint';
            hint.innerHTML = '<span>ℹ️ Click any probe row above to inspect its spatial coordinates, standoff distance, and live waveform.</span>';
            sectionBox.appendChild(hint);
        }

        container.appendChild(sectionBox);
    }

    private renderInlineGaugeInspector(
        container: HTMLElement,
        node: Node,
        gaugeIdx: number,
        targetModel: any,
        gauges: any[],
        is3D: boolean,
        is1D: boolean,
        xMin: number,
        xMax: number,
        yMin: number,
        yMax: number,
        zMin: number,
        zMax: number,
        rMin: number,
        rMax: number
    ): void {
        const gauge = gauges[gaugeIdx] || { id: `G${gaugeIdx + 1}`, name: `Gauge ${gaugeIdx + 1}`, x: 0.0, y: 0.0, z: 0.0, r: 0.0, plot: true, active: true };

        const inspectorBox = document.createElement('div');
        inspectorBox.className = 'property-gauge-inspector-box';

        // Header
        const header = document.createElement('div');
        header.className = 'property-gauge-inspector-header';
        header.innerHTML = `
            <div style="font-weight: bold; font-size: 12px; color: #38bdf8;">
                Probe #${gaugeIdx + 1}: ${gauge.name || gauge.id}
            </div>
        `;

        const deselectBtn = document.createElement('button');
        deselectBtn.className = 'property-gauge-close-btn';
        deselectBtn.innerHTML = '✕ Deselect';
        deselectBtn.title = 'Unfocus probe';
        deselectBtn.onclick = () => {
            this.stateManager.setSelectedGaugeIndex(null);
            this.render(true);
        };
        header.appendChild(deselectBtn);
        inspectorBox.appendChild(header);

        const updateGauge = (changes: Partial<typeof gauge>, invalidate: boolean = true) => {
            const updatedGauge = { ...gauge, ...changes };
            const updatedGauges = [...gauges];
            updatedGauges[gaugeIdx] = updatedGauge;
            if (invalidate && targetModel) {
                this.stateManager.updateNodeParameters(node.id, { gauges: updatedGauges });
                this.stateManager.setModelStatus(targetModel.id, 'UNINITIALIZED');
            } else {
                this.stateManager.updateNodeParametersInPlace(node.id, { gauges: updatedGauges });
            }
            const vpNode = targetModel?.nodes.find((n: any) => n.type === 'Telemetry3DViewport');
            if (vpNode) {
                this.stateManager.updateNodeParametersInPlace(vpNode.id, { _gauge_ts: Date.now() });
            }
        };

        // Standoff Physics
        const chargeNode = targetModel?.nodes.find((n: any) => n.type === 'Charge3D' || n.type === 'Charge2D' || n.type === 'Charge1D');
        const detNode = targetModel?.nodes.find((n: any) => n.type === 'TriggerLocation3D' || n.type === 'TriggerLocation' || n.type === 'DetonatorLocation3D' || n.type === 'DetonatorLocation');
        let chargeCenter: { x: number; y: number; z: number } | null = null;
        let chargeMass: number | null = null;
        if (chargeNode) {
            const p = chargeNode.parameters;
            chargeCenter = {
                x: Number(p.center_x ?? p.x ?? 0.0),
                y: Number(p.center_y ?? p.y ?? 0.0),
                z: Number(p.center_z ?? p.z ?? p.center_r ?? 0.0)
            };
            if (p.charge_mass !== undefined) chargeMass = Number(p.charge_mass);
        } else if (detNode) {
            const p = detNode.parameters;
            chargeCenter = {
                x: Number(p.detonator_x ?? p.trigger_x ?? p.det_x ?? p.x ?? 0.0),
                y: Number(p.detonator_y ?? p.trigger_y ?? p.det_y ?? p.y ?? 0.0),
                z: Number(p.detonator_z ?? p.trigger_z ?? p.det_z ?? p.z ?? p.detonator_r ?? p.trigger_r ?? 0.0)
            };
        }

        if (chargeCenter) {
            const gx = gauge.x !== undefined ? Number(gauge.x) : (gauge.r !== undefined ? Number(gauge.r) : 0.0);
            const gy = gauge.y !== undefined ? Number(gauge.y) : 0.0;
            const gz = gauge.z !== undefined ? Number(gauge.z) : 0.0;
            const dist = is3D
                ? Math.sqrt(Math.pow(gx - chargeCenter.x, 2) + Math.pow(gy - chargeCenter.y, 2) + Math.pow(gz - chargeCenter.z, 2))
                : (is1D ? Math.abs(gx) : Math.sqrt(Math.pow(gx - chargeCenter.x, 2) + Math.pow(gz - chargeCenter.z, 2)));

            const standoffCard = document.createElement('div');
            standoffCard.className = 'property-gauge-standoff-card';
            let zScaledStr = '';
            if (chargeMass && chargeMass > 0) {
                const zVal = dist / Math.cbrt(chargeMass);
                zScaledStr = ` · Scaled Standoff Z = <strong style="color: #38bdf8;">${zVal.toFixed(3)}</strong> m/kg^(1/3)`;
            }
            standoffCard.innerHTML = `<span>🎯 Standoff R = <strong style="color: #38bdf8;">${dist.toFixed(3)} m</strong>${zScaledStr}</span>`;
            inspectorBox.appendChild(standoffCard);
        }

        const createGaugeAccordion = (secId: string, secTitle: string, buildTableFn: () => HTMLElement) => {
            const fullId = `gauge_${node.id}_${gaugeIdx}_${secId}`;
            const isCollapsed = this.collapsedAccordions.has(fullId);
            const acc = document.createElement('div');
            acc.className = `property-accordion ${isCollapsed ? 'collapsed' : 'open'}`;
            const hdr = document.createElement('div');
            hdr.className = 'accordion-header';
            hdr.innerHTML = `<span class="accordion-caret">${isCollapsed ? '▶' : '▼'}</span><span class="accordion-title">${secTitle}</span>`;
            hdr.addEventListener('click', () => {
                if (this.collapsedAccordions.has(fullId)) {
                    this.collapsedAccordions.delete(fullId);
                } else {
                    this.collapsedAccordions.add(fullId);
                }
                this.render(true);
            });
            acc.appendChild(hdr);
            if (!isCollapsed) {
                const cnt = document.createElement('div');
                cnt.className = 'accordion-content';
                cnt.appendChild(buildTableFn());
                acc.appendChild(cnt);
            }
            return acc;
        };

        // Accordion 1: Coordinates
        inspectorBox.appendChild(createGaugeAccordion('location', 'Spatial Coordinates (Location)', () => {
            const locTable = document.createElement('table');
            locTable.className = 'property-table';

            if (is3D) {
                const curX = gauge.x !== undefined ? Number(gauge.x) : 0.0;
                locTable.appendChild(this.createTableRow('X-Coordinate [m]', this.createCoordInput(curX, (val) => {
                    updateGauge({ x: val }, true);
                })));

                const curY = gauge.y !== undefined ? Number(gauge.y) : 0.0;
                locTable.appendChild(this.createTableRow('Y-Coordinate [m]', this.createCoordInput(curY, (val) => {
                    updateGauge({ y: val }, true);
                })));

                const curZ = gauge.z !== undefined ? Number(gauge.z) : 0.0;
                locTable.appendChild(this.createTableRow('Z-Coordinate [m]', this.createCoordInput(curZ, (val) => {
                    updateGauge({ z: val }, true);
                })));
            } else if (is1D) {
                const curR = gauge.r !== undefined ? Number(gauge.r) : (gauge.x !== undefined ? Number(gauge.x) : 0.0);
                locTable.appendChild(this.createTableRow('Radial Distance R [m]', this.createCoordInput(curR, (val) => {
                    updateGauge({ r: val, x: val }, true);
                })));
            } else {
                const curR = gauge.r !== undefined ? Number(gauge.r) : (gauge.x !== undefined ? Number(gauge.x) : 0.0);
                locTable.appendChild(this.createTableRow('R-Coordinate [m]', this.createCoordInput(curR, (val) => {
                    updateGauge({ r: val }, true);
                })));

                const curZ = gauge.z !== undefined ? Number(gauge.z) : 0.0;
                locTable.appendChild(this.createTableRow('Z-Coordinate [m]', this.createCoordInput(curZ, (val) => {
                    updateGauge({ z: val }, true);
                })));
            }
            return locTable;
        }));

        // Accordion 2: Metadata
        inspectorBox.appendChild(createGaugeAccordion('metadata', 'Probe Identification & Settings', () => {
            const metaTable = document.createElement('table');
            metaTable.className = 'property-table';

            const idInput = document.createElement('input');
            idInput.type = 'text';
            idInput.className = 'property-input text-input';
            idInput.value = gauge.id || gauge.name || `G${gaugeIdx + 1}`;
            idInput.addEventListener('focus', () => idInput.select());
            const commitId = () => {
                updateGauge({ id: idInput.value }, false);
            };
            idInput.addEventListener('change', commitId);
            idInput.addEventListener('blur', commitId);
            metaTable.appendChild(this.createTableRow('Probe Identifier / ID', idInput));

            const nameInput = document.createElement('input');
            nameInput.type = 'text';
            nameInput.className = 'property-input text-input';
            nameInput.value = gauge.name || gauge.id || `Gauge ${gaugeIdx + 1}`;
            nameInput.addEventListener('focus', () => nameInput.select());
            const commitName = () => {
                updateGauge({ name: nameInput.value }, false);
            };
            nameInput.addEventListener('change', commitName);
            nameInput.addEventListener('blur', commitName);
            metaTable.appendChild(this.createTableRow('Display Name', nameInput));

            metaTable.appendChild(this.createTableRow('Active Plotting', this.createCheckbox(gauge.plot !== false, (val) => {
                updateGauge({ plot: val }, false);
                this.render(true);
            })));

            return metaTable;
        }));

        // Accordion 3: Waveform
        inspectorBox.appendChild(createGaugeAccordion('telemetry', 'Live Telemetry & Waveform Interrogation', () => {
            const teleBox = document.createElement('div');
            teleBox.className = 'property-gauge-telemetry-box';
            teleBox.style.padding = '8px';
            teleBox.style.display = 'flex';
            teleBox.style.flexDirection = 'column';
            teleBox.style.gap = '8px';

            let times: number[] = [];
            let pressures: number[] = [];
            let impulses: number[] = [];
            let pMax = 0.0;
            let impMax = 0.0;

            const tData = this.stateManager.telemetryStore.get(node.id)
                || (targetModel ? this.stateManager.telemetryStore.get(`${targetModel.id}-gauges`) : undefined);
            if (tData && tData.gauges_history) {
                const gId = gauge.id || gauge.name || `G${gaugeIdx + 1}`;
                const gh = tData.gauges_history.find((h: any) => h.id === gId || h.id === String(gaugeIdx));
                if (gh && gh.channel_values) {
                    pressures = gh.channel_values[0] || [];
                    impulses = gh.channel_values[8] || [];
                    times = tData.times || tData.gauge_times || [];
                    for (const p of pressures) {
                        if (p > pMax) pMax = p;
                    }
                    for (const imp of impulses) {
                        if (imp > impMax) impMax = imp;
                    }
                }
            }

            const metricsRow = document.createElement('div');
            metricsRow.style.display = 'flex';
            metricsRow.style.gap = '8px';
            metricsRow.style.fontSize = '11px';

            const pMaxBadge = document.createElement('div');
            pMaxBadge.style.background = 'rgba(239, 68, 68, 0.15)';
            pMaxBadge.style.border = '1px solid rgba(239, 68, 68, 0.4)';
            pMaxBadge.style.borderRadius = '4px';
            pMaxBadge.style.padding = '4px 8px';
            pMaxBadge.style.color = '#f87171';
            pMaxBadge.style.fontWeight = 'bold';
            pMaxBadge.innerHTML = `P_max: <span style="font-family: monospace;">${(pMax / 1e3).toFixed(1)} kPa</span>`;
            metricsRow.appendChild(pMaxBadge);

            const impBadge = document.createElement('div');
            impBadge.style.background = 'rgba(56, 189, 248, 0.15)';
            impBadge.style.border = '1px solid rgba(56, 189, 248, 0.4)';
            impBadge.style.borderRadius = '4px';
            impBadge.style.padding = '4px 8px';
            impBadge.style.color = '#38bdf8';
            impBadge.style.fontWeight = 'bold';
            impBadge.innerHTML = `Impulse: <span style="font-family: monospace;">${impMax.toFixed(1)} Pa·s</span>`;
            metricsRow.appendChild(impBadge);

            teleBox.appendChild(metricsRow);

            const canvasContainer = document.createElement('div');
            canvasContainer.style.width = '100%';
            canvasContainer.style.height = '60px';
            canvasContainer.style.background = '#0d1117';
            canvasContainer.style.border = '1px solid rgba(255, 255, 255, 0.1)';
            canvasContainer.style.borderRadius = '4px';
            canvasContainer.style.overflow = 'hidden';
            canvasContainer.style.position = 'relative';

            const canvas = document.createElement('canvas');
            canvas.style.width = '100%';
            canvas.style.height = '100%';
            canvas.style.display = 'block';
            canvasContainer.appendChild(canvas);
            teleBox.appendChild(canvasContainer);

            requestAnimationFrame(() => {
                const rect = canvasContainer.getBoundingClientRect();
                const dpr = window.devicePixelRatio || 1;
                canvas.width = Math.max(10, Math.floor(rect.width * dpr));
                canvas.height = Math.max(10, Math.floor(rect.height * dpr));
                const ctx = canvas.getContext('2d');
                if (!ctx) return;
                ctx.scale(dpr, dpr);

                const w = rect.width;
                const h = rect.height;
                ctx.clearRect(0, 0, w, h);

                if (pressures.length < 2) {
                    ctx.fillStyle = '#64748b';
                    ctx.font = '11px monospace';
                    ctx.textAlign = 'center';
                    ctx.textBaseline = 'middle';
                    ctx.fillText('Awaiting Telemetry...', w / 2, h / 2);
                    return;
                }

                const minP = Math.min(...pressures);
                const maxP = Math.max(...pressures);
                const range = (maxP - minP) || 1.0;

                ctx.strokeStyle = '#38bdf8';
                ctx.lineWidth = 1.5;
                ctx.beginPath();
                for (let i = 0; i < pressures.length; ++i) {
                    const cx = (i / (pressures.length - 1)) * (w - 10) + 5;
                    const cy = h - 5 - ((pressures[i] - minP) / range) * (h - 10);
                    if (i === 0) ctx.moveTo(cx, cy);
                    else ctx.lineTo(cx, cy);
                }
                ctx.stroke();
            });

            const actionsRow = document.createElement('div');
            actionsRow.style.display = 'flex';
            actionsRow.style.gap = '8px';

            const pinnedIds: string[] = node.parameters.pinned_probe_ids || [];
            const isPinned = pinnedIds.includes(gauge.id || '') || pinnedIds.includes(String(gaugeIdx));

            const pinBtn = document.createElement('button');
            pinBtn.className = 'property-action-btn';
            pinBtn.style.flex = '1';
            pinBtn.style.padding = '5px 10px';
            pinBtn.style.fontSize = '11px';
            pinBtn.style.borderRadius = '4px';
            pinBtn.style.cursor = 'pointer';
            pinBtn.style.background = isPinned ? 'rgba(234, 179, 8, 0.2)' : 'rgba(255, 255, 255, 0.05)';
            pinBtn.style.border = isPinned ? '1px solid #eab308' : '1px solid rgba(255, 255, 255, 0.15)';
            pinBtn.style.color = isPinned ? '#fde047' : '#e2e8f0';
            pinBtn.innerHTML = isPinned ? '📌 Pinned' : '📌 Pin to Watch';
            pinBtn.onclick = () => {
                let nextPinned: string[];
                const gId = gauge.id || String(gaugeIdx);
                if (isPinned) {
                    nextPinned = pinnedIds.filter(id => id !== gId && id !== String(gaugeIdx));
                } else {
                    nextPinned = [...pinnedIds, gId];
                }
                this.stateManager.updateNodeParametersInPlace(node.id, { pinned_probe_ids: nextPinned });
                this.render(true);
            };
            actionsRow.appendChild(pinBtn);

            const csvBtn = document.createElement('button');
            csvBtn.className = 'property-action-btn';
            csvBtn.style.flex = '1';
            csvBtn.style.padding = '5px 10px';
            csvBtn.style.fontSize = '11px';
            csvBtn.style.borderRadius = '4px';
            csvBtn.style.cursor = 'pointer';
            csvBtn.style.background = 'rgba(255, 255, 255, 0.05)';
            csvBtn.style.border = '1px solid rgba(255, 255, 255, 0.15)';
            csvBtn.style.color = '#e2e8f0';
            csvBtn.innerHTML = '💾 CSV';
            csvBtn.onclick = () => {
                let csv = 'time_s,pressure_Pa,impulse_Pas\n';
                for (let i = 0; i < times.length; ++i) {
                    csv += `${times[i]},${pressures[i] ?? 0.0},${impulses[i] ?? 0.0}\n`;
                }
                const blob = new Blob([csv], { type: 'text/csv' });
                const url = URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                a.download = `probe_${gauge.id || gaugeIdx + 1}.csv`;
                a.click();
                URL.revokeObjectURL(url);
            };
            actionsRow.appendChild(csvBtn);

            const dupBtn = document.createElement('button');
            dupBtn.className = 'property-action-btn';
            dupBtn.style.flex = '1';
            dupBtn.style.padding = '5px 10px';
            dupBtn.style.fontSize = '11px';
            dupBtn.style.borderRadius = '4px';
            dupBtn.style.cursor = 'pointer';
            dupBtn.style.background = 'rgba(255, 255, 255, 0.05)';
            dupBtn.style.border = '1px solid rgba(255, 255, 255, 0.15)';
            dupBtn.style.color = '#e2e8f0';
            dupBtn.innerHTML = '📑 Dup';
            dupBtn.onclick = () => {
                const nextId = gauges.length + 1;
                const dup = {
                    ...gauge,
                    id: `G${nextId}`,
                    name: `${gauge.name || gauge.id} (Copy)`,
                    x: gauge.x !== undefined ? gauge.x + 0.05 : undefined,
                    y: gauge.y !== undefined ? gauge.y + 0.05 : undefined,
                    z: gauge.z !== undefined ? gauge.z + 0.05 : undefined,
                    r: gauge.r !== undefined ? gauge.r + 0.05 : undefined
                };
                const updated = [...gauges, dup];
                this.stateManager.updateNodeParameters(node.id, { gauges: updated });
                if (targetModel) this.stateManager.setModelStatus(targetModel.id, 'UNINITIALIZED');
                this.stateManager.setSelectedGaugeIndex(updated.length - 1);
                this.render(true);
            };
            actionsRow.appendChild(dupBtn);

            const delBtn = document.createElement('button');
            delBtn.className = 'property-action-btn';
            delBtn.style.padding = '5px 10px';
            delBtn.style.fontSize = '11px';
            delBtn.style.borderRadius = '4px';
            delBtn.style.cursor = 'pointer';
            delBtn.style.background = 'rgba(239, 68, 68, 0.15)';
            delBtn.style.border = '1px solid rgba(239, 68, 68, 0.4)';
            delBtn.style.color = '#f87171';
            delBtn.innerHTML = '🗑 Delete';
            delBtn.onclick = () => {
                const updatedGauges = gauges.filter((_, i) => i !== gaugeIdx);
                this.stateManager.updateNodeParameters(node.id, { gauges: updatedGauges });
                if (targetModel) this.stateManager.setModelStatus(targetModel.id, 'UNINITIALIZED');
                this.stateManager.setSelectedGaugeIndex(null);
                this.render(true);
            };
            actionsRow.appendChild(delBtn);

            teleBox.appendChild(actionsRow);
            return teleBox;
        }));

        container.appendChild(inspectorBox);
    }

    private renderSingleSliceDisplay(container: HTMLElement, node: Node, sliceIdx: number): void {
        const slices: any[] = this.getSlicesForNode(node);
        const slice = slices[sliceIdx];
        if (!slice) {
            this.stateManager.setSelectedSliceIndex(null);
            this.render(true);
            return;
        }

        const targetModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
        const state = this.stateManager.getCurrentState();

        const updateSlice = (changes: Partial<typeof slice>) => {
            const updatedSlice = { ...slice, ...changes };
            const updatedSlices = [...slices];
            updatedSlices[sliceIdx] = updatedSlice;
            this.updateDisplayParam(node, 'slices', updatedSlices);
            (window as any).transportController?.onSliceConfigChange?.(updatedSlices);
        };

        const groupId = `slice_${node.id}_${sliceIdx}_display`;
        const { accordion, content } = this.buildAccordion(groupId, `Slice #${sliceIdx} (${getSliceAxisLabel(slice.axis)}) Representation`);

        if (content) {
            const bar = document.createElement('div');
            bar.style.display = 'flex';
            bar.style.justifyContent = 'space-between';
            bar.style.alignItems = 'center';
            bar.style.marginBottom = '8px';
            bar.style.padding = '4px 6px';
            bar.style.background = 'rgba(15, 23, 42, 0.6)';
            bar.style.borderRadius = '4px';
            bar.style.border = '1px solid #1e293b';

            const backBtn = document.createElement('button');
            backBtn.className = 'property-action-btn';
            backBtn.innerHTML = '<span>⬅ All Slices</span>';
            backBtn.title = 'Back to Slice Planes Overview';
            backBtn.addEventListener('click', () => {
                this.stateManager.setSelectedSliceIndex(null);
                (window as any).transportController?.setActiveSliceIndex?.(null);
                this.render(true);
            });

            const delBtn = document.createElement('button');
            delBtn.className = 'property-action-btn danger';
            delBtn.style.color = '#ef4444';
            delBtn.innerHTML = '<span>🗑 Delete</span>';
            delBtn.title = 'Delete this slice plane';
            delBtn.addEventListener('click', () => {
                const updatedSlices = slices.filter((_, i) => i !== sliceIdx);
                this.updateDisplayParam(node, 'slices', updatedSlices);
                this.stateManager.setSelectedSliceIndex(null);
                (window as any).transportController?.setActiveSliceIndex?.(null);
                (window as any).transportController?.onSliceConfigChange?.(updatedSlices);
                this.render(true);
            });

            bar.appendChild(backBtn);
            bar.appendChild(delBtn);
            content.appendChild(bar);

            const table = document.createElement('table');
            table.className = 'property-table';

            // 1. Visibility in Viewport
            const isVisible = slice.enabled !== false;
            table.appendChild(this.createTableRow('Active in Viewport', this.createCheckbox(isVisible, (val) => {
                updateSlice({ enabled: val });
            })));

            // 2. Normal Axis
            const axisOptions = [
                { value: 'xy', label: 'XY / Axial (Z-Normal)' },
                { value: 'xz', label: 'XZ / Frontal (Y-Normal)' },
                { value: 'yz', label: 'YZ / Lateral (X-Normal)' }
            ];
            table.appendChild(this.createTableRow('Normal Axis', this.createDropdown(axisOptions, slice.axis || 'xy', (val) => {
                const bounds = resolveSliceDomainBounds(val, node, state, targetModel);
                const clampedOffset = Math.max(bounds.min, Math.min(bounds.max, slice.offset ?? 0.0));
                updateSlice({ axis: val, offset: clampedOffset });
                this.render(true);
            })));

            // 3. Offset Position
            const bounds = resolveSliceDomainBounds(slice.axis || 'xy', node, state, targetModel);
            const offsetVal = slice.offset !== undefined ? Number(slice.offset) : (bounds.min + bounds.max) / 2.0;
            table.appendChild(this.createTableRow('Offset Position [m]', this.createPrecisionFloatInput(offsetVal, bounds.min, bounds.max, bounds.step, (val) => {
                updateSlice({ offset: val });
            })));

            // 4. Field Quantity
            const quantities = ['pressure', 'density', 'velocity', 'energy', 'species1', 'species2', 'species3', 'peak_overpressure', 'peak_impulse', 'vonMises', 'temperature', 'plastic_strain', 'damage'];
            const curQty = canonicalizeQuantity(slice.quantity || slice.quantities?.[0] || 'pressure');
            table.appendChild(this.createTableRow('Field Quantity', this.createDropdown(quantities, curQty, (val) => {
                updateSlice({ quantity: val, quantities: [val] });
            })));

            // 5. Colormap Selector
            const colormaps = ['rainbow', 'rainbow-blended-white', 'viridis', 'plasma', 'turbo', 'jet', 'coolwarm', 'inferno', 'cividis', 'magma', 'grayscale'];
            const currentCmap = slice.colormap || 'rainbow';
            table.appendChild(this.createTableRow('Colormap', this.createDropdown(colormaps, currentCmap, (val) => {
                updateSlice({ colormap: val });
            })));

            // 6. Auto Dynamic Range
            const autoRange = slice.auto_scale !== false;
            table.appendChild(this.createTableRow('Auto Scalar Range', this.createCheckbox(autoRange, (val) => {
                updateSlice({ auto_scale: val });
            })));

            // 7. Min / Max Scalar Value
            table.appendChild(this.createTableRow('Min Value (Pa / m/s)', this.createNumberInput(slice.min_val !== undefined ? Number(slice.min_val) : 0, (val) => {
                updateSlice({ min_val: val });
            })));
            table.appendChild(this.createTableRow('Max Value (Pa / m/s)', this.createNumberInput(slice.max_val !== undefined ? Number(slice.max_val) : 1000000, (val) => {
                updateSlice({ max_val: val });
            })));

            // 8. Logarithmic Scale
            table.appendChild(this.createTableRow('Logarithmic Scale', this.createCheckbox(slice.log_scale === true, (val) => {
                updateSlice({ log_scale: val });
            })));

            // 9. Show Colorbar Legend
            table.appendChild(this.createTableRow('Show Colorbar Legend', this.createCheckbox(slice.show_colorbar === true, (val) => {
                updateSlice({ show_colorbar: val });
            })));

            // 10. Representation Mode
            const repModes = ['Surface / Colormapped Plane', 'Wireframe Grid', 'Isocontour Lines Only'];
            const currentRep = slice.representation || 'Surface / Colormapped Plane';
            table.appendChild(this.createTableRow('Representation', this.createDropdown(repModes, currentRep, (val) => {
                updateSlice({ representation: val });
            })));

            // 11. Opacity Slider
            const currentOpacity = slice.opacity !== undefined ? Number(slice.opacity) : 1.0;
            table.appendChild(this.createTableRow('Opacity', this.createSlider(0.0, 1.0, 0.05, currentOpacity, (val) => {
                updateSlice({ opacity: val });
            })));

            // 12. Stride
            const strideOptions = [
                { value: '1', label: '1 (Full Resolution)' },
                { value: '2', label: '2 (Half Stride)' },
                { value: '4', label: '4 (Quarter Stride)' }
            ];
            const curStride = String(slice.stride || 1);
            table.appendChild(this.createTableRow('Sampling Stride', this.createDropdown(strideOptions, curStride, (val) => {
                updateSlice({ stride: Number(val) });
            })));

            // 13. Bilinear Interpolation
            table.appendChild(this.createTableRow('Bilinear Interpolation', this.createCheckbox(slice.interpolate !== false, (val) => {
                updateSlice({ interpolate: val });
            })));

            content.appendChild(table);
        }
        container.appendChild(accordion);
    }

    private renderPrimitiveGeometrySection(container: HTMLElement, node: Node): void {
        const primitives: any[] = Array.isArray(node.parameters.primitives) ? node.parameters.primitives : [];
        const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();

        const commitPrimitives = (updated: any[], nextSelectedIdx?: number) => {
            if (nextSelectedIdx !== undefined) {
                this.selectedPrimitiveIndexMap.set(node.id, nextSelectedIdx);
            }
            this.stateManager.updateNodeParameters(node.id, { primitives: updated });
            if (owningModel) {
                this.stateManager.setModelStatus(owningModel.id, 'UNINITIALIZED');
            }
            this.render(true);
        };

        let selectedIdx = this.selectedPrimitiveIndexMap.get(node.id) ?? 0;
        if (primitives.length === 0) {
            selectedIdx = -1;
        } else if (selectedIdx < 0 || selectedIdx >= primitives.length) {
            selectedIdx = 0;
        }
        this.selectedPrimitiveIndexMap.set(node.id, selectedIdx);

        const sectionBox = document.createElement('div');
        sectionBox.className = 'property-gauge-array-card';

        // Header
        const header = document.createElement('div');
        header.className = 'property-gauge-header';
        const boxesCount = primitives.filter(p => p.type === 'box' || p.type === 'cuboid' || p.type === 'cube').length;
        const cylCount = primitives.filter(p => p.type === 'cylinder').length;
        const wedgeCount = primitives.filter(p => p.type === 'wedge').length;
        const summaryParts: string[] = [];
        if (boxesCount > 0) summaryParts.push(`${boxesCount} Boxes`);
        if (cylCount > 0) summaryParts.push(`${cylCount} Cyl`);
        if (wedgeCount > 0) summaryParts.push(`${wedgeCount} Wedges`);
        header.innerHTML = `
            <div class="property-gauge-header-title">
                <span style="font-size: 14px;">🔷</span>
                <strong>CSG Primitives Editor</strong>
                <span class="property-gauge-badge">${primitives.length} shapes</span>
                ${summaryParts.length > 0 ? `<span class="property-gauge-badge active">${summaryParts.join(' · ')}</span>` : ''}
            </div>
        `;
        sectionBox.appendChild(header);

        // Toolbar: Add Shape Buttons
        const toolbar = document.createElement('div');
        toolbar.className = 'property-gauge-toolbar';
        toolbar.style.justifyContent = 'flex-start';

        const btnGroup = document.createElement('div');
        btnGroup.className = 'property-gauge-actions';
        btnGroup.style.width = '100%';

        const createAddBtn = (labelStr: string, shapeType: string, defaultParams: Record<string, any>) => {
            const btn = document.createElement('button');
            btn.className = 'property-action-btn primary';
            btn.style.flex = '1';
            btn.textContent = `+ ${labelStr}`;
            btn.title = `Add a new ${labelStr} primitive`;
            btn.onclick = (e) => {
                e.preventDefault();
                const displayType = shapeType === 'cuboid' ? 'Box' : (shapeType.charAt(0).toUpperCase() + shapeType.slice(1));
                const nameStr = `${displayType} ${primitives.length + 1}`;
                const updated = [...primitives, { type: shapeType, name: nameStr, subtractive: false, ...defaultParams }];
                commitPrimitives(updated, updated.length - 1);
            };
            return btn;
        };

        btnGroup.appendChild(createAddBtn('Box / Cuboid', 'cuboid', { xmin: 0.0, xmax: 0.2, ymin: 0.0, ymax: 0.2, zmin: 0.0, zmax: 0.2, voxelization_method: 'use_node_default' }));
        btnGroup.appendChild(createAddBtn('Cylinder', 'cylinder', { x: 0.5, y: 0.5, z: 0.5, radius: 0.1, length: 0.2, orientation: 'Z', voxelization_method: 'use_node_default' }));
        btnGroup.appendChild(createAddBtn('Wedge', 'wedge', { xmin: 0.0, xmax: 0.2, ymin: 0.0, ymax: 0.2, zmin: 0.0, zmax: 0.2, orientation: '+X', voxelization_method: 'use_node_default' }));
        toolbar.appendChild(btnGroup);
        sectionBox.appendChild(toolbar);

        // Primitives List Table
        const tableWrap = document.createElement('div');
        tableWrap.className = 'property-gauge-table-wrap';

        if (primitives.length === 0) {
            const emptyNotice = document.createElement('div');
            emptyNotice.className = 'property-gauge-empty';
            emptyNotice.innerHTML = `<span>No CSG primitives defined. Add a Box, Cylinder, or Wedge above.</span>`;
            tableWrap.appendChild(emptyNotice);
        } else {
            const table = document.createElement('table');
            table.className = 'property-gauge-table';
            const thead = document.createElement('thead');
            thead.innerHTML = `
                <tr>
                    <th style="width: 28px;">#</th>
                    <th>Name</th>
                    <th style="width: 64px;">Type</th>
                    <th style="width: 44px;">Op</th>
                    <th style="width: 48px; text-align: center;">Order</th>
                    <th style="width: 28px; text-align: right;">Del</th>
                </tr>
            `;
            table.appendChild(thead);

            const tbody = document.createElement('tbody');
            primitives.forEach((prim: any, idx: number) => {
                const tr = document.createElement('tr');
                tr.className = `property-gauge-row ${idx === selectedIdx ? 'selected' : ''}`;
                tr.style.cursor = 'pointer';
                tr.onclick = () => {
                    this.selectedPrimitiveIndexMap.set(node.id, idx);
                    this.render(true);
                };

                const tdIdx = document.createElement('td');
                tdIdx.className = 'mono';
                tdIdx.textContent = `#${idx + 1}`;
                tr.appendChild(tdIdx);

                const tdName = document.createElement('td');
                tdName.textContent = prim.name || `${String(prim.type || 'shape').toUpperCase()} ${idx + 1}`;
                tdName.style.fontWeight = idx === selectedIdx ? '600' : '400';
                tr.appendChild(tdName);

                const tdType = document.createElement('td');
                const pType = String(prim.type || 'cuboid');
                const typeLabel = (pType === 'cuboid' || pType === 'box' || pType === 'cube') ? 'Box' : (pType.charAt(0).toUpperCase() + pType.slice(1));
                tdType.innerHTML = `<span style="font-size: 10px; padding: 1px 5px; border-radius: 3px; background: rgba(56, 189, 248, 0.15); color: #38bdf8;">${typeLabel}</span>`;
                tr.appendChild(tdType);

                const tdOp = document.createElement('td');
                const opBtn = document.createElement('button');
                opBtn.className = 'property-action-btn';
                opBtn.style.padding = '1px 5px';
                opBtn.style.fontSize = '10px';
                opBtn.textContent = prim.subtractive ? 'Sub' : 'Add';
                opBtn.style.color = prim.subtractive ? '#f87171' : '#4ade80';
                opBtn.title = prim.subtractive ? 'Subtractive (cutout). Click to toggle Additive.' : 'Additive solid. Click to toggle Subtractive.';
                opBtn.onclick = (e) => {
                    e.stopPropagation();
                    const updated = [...primitives];
                    updated[idx] = { ...prim, subtractive: !prim.subtractive };
                    commitPrimitives(updated, idx);
                };
                tdOp.appendChild(opBtn);
                tr.appendChild(tdOp);

                const tdOrder = document.createElement('td');
                tdOrder.style.textAlign = 'center';
                tdOrder.style.whiteSpace = 'nowrap';
                const upBtn = document.createElement('button');
                upBtn.textContent = '▲';
                upBtn.disabled = idx === 0;
                upBtn.style.cssText = `background: transparent; border: none; color: ${idx > 0 ? '#ccc' : '#444'}; cursor: ${idx > 0 ? 'pointer' : 'default'}; font-size: 9px; padding: 0 3px;`;
                upBtn.onclick = (e) => {
                    e.stopPropagation();
                    if (idx === 0) return;
                    const updated = [...primitives];
                    const tmp = updated[idx - 1];
                    updated[idx - 1] = updated[idx];
                    updated[idx] = tmp;
                    commitPrimitives(updated, idx - 1);
                };
                const downBtn = document.createElement('button');
                downBtn.textContent = '▼';
                downBtn.disabled = idx === primitives.length - 1;
                downBtn.style.cssText = `background: transparent; border: none; color: ${idx < primitives.length - 1 ? '#ccc' : '#444'}; cursor: ${idx < primitives.length - 1 ? 'pointer' : 'default'}; font-size: 9px; padding: 0 3px;`;
                downBtn.onclick = (e) => {
                    e.stopPropagation();
                    if (idx >= primitives.length - 1) return;
                    const updated = [...primitives];
                    const tmp = updated[idx + 1];
                    updated[idx + 1] = updated[idx];
                    updated[idx] = tmp;
                    commitPrimitives(updated, idx + 1);
                };
                tdOrder.appendChild(upBtn);
                tdOrder.appendChild(downBtn);
                tr.appendChild(tdOrder);

                const tdDel = document.createElement('td');
                tdDel.style.textAlign = 'right';
                const delBtn = document.createElement('button');
                delBtn.className = 'property-gauge-del-btn';
                delBtn.textContent = '✕';
                delBtn.title = 'Delete primitive';
                delBtn.onclick = (e) => {
                    e.stopPropagation();
                    const updated = primitives.filter((_: any, i: number) => i !== idx);
                    const nextIdx = updated.length === 0 ? -1 : Math.min(idx, updated.length - 1);
                    commitPrimitives(updated, nextIdx);
                };
                tdDel.appendChild(delBtn);
                tr.appendChild(tdDel);

                tbody.appendChild(tr);
            });
            table.appendChild(tbody);
            tableWrap.appendChild(table);
        }
        sectionBox.appendChild(tableWrap);

        // Selected Primitive Inspector
        const activePrim = selectedIdx >= 0 ? primitives[selectedIdx] : null;
        if (activePrim) {
            const inspectorBox = document.createElement('div');
            inspectorBox.className = 'property-inline-inspector';
            inspectorBox.style.marginTop = '8px';
            inspectorBox.style.padding = '8px';
            inspectorBox.style.background = 'rgba(255, 255, 255, 0.02)';
            inspectorBox.style.border = '1px solid #3c3c3c';
            inspectorBox.style.borderRadius = '4px';

            const pType = String(activePrim.type || 'cuboid');
            const typeTitle = (pType === 'cuboid' || pType === 'box' || pType === 'cube') ? 'CUBOID / BOX' : pType.toUpperCase();
            const inspHdr = document.createElement('div');
            inspHdr.style.cssText = 'display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; padding-bottom: 4px; border-bottom: 1px solid #2d2d2d;';
            inspHdr.innerHTML = `<strong style="font-size: 11px; color: #facc15;">Shape #${selectedIdx + 1} (${typeTitle})</strong>`;

            if (activePrim.xmin !== undefined && activePrim.xmax !== undefined && activePrim.ymin !== undefined && activePrim.ymax !== undefined && activePrim.zmin !== undefined && activePrim.zmax !== undefined) {
                const dx = Math.abs(Number(activePrim.xmax) - Number(activePrim.xmin));
                const dy = Math.abs(Number(activePrim.ymax) - Number(activePrim.ymin));
                const dz = Math.abs(Number(activePrim.zmax) - Number(activePrim.zmin));
                const dimSpan = document.createElement('span');
                dimSpan.style.cssText = 'font-size: 10px; color: #94a3b8; font-family: monospace;';
                dimSpan.textContent = `${dx.toFixed(3)} × ${dy.toFixed(3)} × ${dz.toFixed(3)} m`;
                inspHdr.appendChild(dimSpan);
            }
            inspectorBox.appendChild(inspHdr);

            const propTable = document.createElement('table');
            propTable.className = 'property-table';

            const updatePrimField = (key: string, val: any) => {
                const updated = [...primitives];
                updated[selectedIdx] = { ...activePrim, [key]: val };
                commitPrimitives(updated, selectedIdx);
            };

            // Name
            const nameInput = document.createElement('input');
            nameInput.type = 'text';
            nameInput.className = 'property-input';
            nameInput.value = String(activePrim.name ?? `${typeTitle} ${selectedIdx + 1}`);
            nameInput.onchange = () => updatePrimField('name', nameInput.value);
            propTable.appendChild(this.createTableRow('Shape Name', nameInput));

            // Subtractive
            propTable.appendChild(this.createTableRow('Subtractive (Cutout)', this.createCheckbox(!!activePrim.subtractive, (val) => {
                updatePrimField('subtractive', val);
            })));

            // Voxelization Method
            const voxSelect = document.createElement('select');
            voxSelect.className = 'property-select';
            const voxOpts = [
                { value: 'use_node_default', label: 'Use Node Default' },
                { value: 'watertight_floodfill', label: 'Watertight Floodfill' },
                { value: 'watertight_raycast', label: 'Watertight Raycast' },
                { value: 'thin_shell', label: 'Thin Shell' },
                { value: 'winding_number', label: 'Winding Number' }
            ];
            const curVox = String(activePrim.voxelization_method || 'use_node_default');
            voxOpts.forEach(o => {
                const opt = document.createElement('option');
                opt.value = o.value;
                opt.textContent = o.label;
                if (o.value === curVox) opt.selected = true;
                voxSelect.appendChild(opt);
            });
            voxSelect.onchange = () => updatePrimField('voxelization_method', voxSelect.value);
            propTable.appendChild(this.createTableRow('Voxelization Override', voxSelect));

            // Orientation (for cylinder / wedge)
            if (pType === 'cylinder' || pType === 'wedge' || activePrim.orientation !== undefined) {
                const orientSelect = document.createElement('select');
                orientSelect.className = 'property-select';
                const orientOpts = pType === 'cylinder' ? ['X', 'Y', 'Z'] : ['+X', '-X', '+Y', '-Y'];
                const curOrient = String(activePrim.orientation || orientOpts[0]);
                orientOpts.forEach(o => {
                    const opt = document.createElement('option');
                    opt.value = o;
                    opt.textContent = o;
                    if (o === curOrient) opt.selected = true;
                    orientSelect.appendChild(opt);
                });
                if (!orientOpts.includes(curOrient)) {
                    const customOpt = document.createElement('option');
                    customOpt.value = curOrient;
                    customOpt.textContent = curOrient;
                    customOpt.selected = true;
                    orientSelect.appendChild(customOpt);
                }
                orientSelect.onchange = () => updatePrimField('orientation', orientSelect.value);
                propTable.appendChild(this.createTableRow('Orientation', orientSelect));
            }

            // Geometry Numeric Fields
            const labelMap: Record<string, string> = {
                xmin: 'X Min', xmax: 'X Max',
                ymin: 'Y Min', ymax: 'Y Max',
                zmin: 'Z Min', zmax: 'Z Max',
                x: 'Center X', y: 'Center Y', z: 'Center Z',
                radius: 'Radius', length: 'Length'
            };
            const orderedKeys = ['xmin', 'xmax', 'ymin', 'ymax', 'zmin', 'zmax', 'x', 'y', 'z', 'radius', 'length'];
            const extraNumericKeys = Object.keys(activePrim).filter(k =>
                !['type', 'name', 'subtractive', 'voxelization_method', 'orientation', ...orderedKeys].includes(k) &&
                typeof activePrim[k] === 'number'
            );

            for (const k of [...orderedKeys, ...extraNumericKeys]) {
                if (activePrim[k] === undefined) continue;
                const numInput = document.createElement('input');
                numInput.type = 'number';
                numInput.step = 'any';
                numInput.className = 'property-input';
                numInput.value = String(activePrim[k]);
                numInput.onchange = () => {
                    const parsed = Number(numInput.value);
                    if (!Number.isNaN(parsed)) {
                        updatePrimField(k, parsed);
                    }
                };
                propTable.appendChild(this.createTableRow(labelMap[k] || this.formatKeyToLabel(k), numInput, undefined, undefined, 'm'));
            }

            inspectorBox.appendChild(propTable);
            sectionBox.appendChild(inspectorBox);
        }

        container.appendChild(sectionBox);
    }

    private renderSlicesOverviewSection(container: HTMLElement, node: Node): void {
        const slices: any[] = this.getSlicesForNode(node);

        const groupId = `slices_overview_${node.id}`;
        const isCollapsed = this.collapsedAccordions.has(groupId);
        const sliceAccordion = document.createElement('div');
        sliceAccordion.className = `property-accordion ${isCollapsed ? 'collapsed' : 'open'}`;

        const header = document.createElement('div');
        header.className = 'accordion-header';
        header.innerHTML = `
            <span class="accordion-caret">${isCollapsed ? '▶' : '▼'}</span>
            <span class="accordion-title">Orthogonal Slice Planes (${slices.length})</span>
        `;
        header.addEventListener('click', () => {
            if (this.collapsedAccordions.has(groupId)) {
                this.collapsedAccordions.delete(groupId);
            } else {
                this.collapsedAccordions.add(groupId);
            }
            this.render(true);
        });
        sliceAccordion.appendChild(header);

        if (!isCollapsed) {
            const content = document.createElement('div');
            content.className = 'accordion-content';

            if (slices.length === 0) {
                const emptyNotice = document.createElement('div');
                emptyNotice.style.padding = '8px 12px';
                emptyNotice.style.fontSize = '11px';
                emptyNotice.style.color = '#94a3b8';
                emptyNotice.textContent = 'No slice planes currently defined on this viewport.';
                content.appendChild(emptyNotice);
            } else {
                const sliceTabsRow = document.createElement('div');
                sliceTabsRow.className = 'property-slice-pills';

                slices.forEach((sl: any, idx: number) => {
                    const pill = document.createElement('button');
                    pill.className = 'property-slice-pill';
                    let qLabel = sl.quantity || sl.quantities?.[0] || 'pressure';
                    if (qLabel === 'species1' || qLabel === 'products' || qLabel === 'detonation_products' || qLabel === 'reacted') qLabel = 'Products';
                    else if (qLabel === 'species2' || qLabel === 'unreacted') qLabel = 'Unburnt';
                    else if (qLabel === 'species3' || qLabel === 'air') qLabel = 'Air';
                    pill.innerHTML = `<span>${sl.enabled !== false ? '👁' : '🚫'}</span> <span>#${idx} ${getSliceAxisLabel(sl.axis)} (${qLabel})</span>`;
                    pill.title = `Inspect Slice #${idx}`;
                    pill.addEventListener('click', () => {
                        this.stateManager.setSelectedSliceIndex(idx);
                        (window as any).transportController?.setActiveSliceIndex?.(idx);
                        this.render(true);
                    });
                    sliceTabsRow.appendChild(pill);
                });

                content.appendChild(sliceTabsRow);
            }

            const actionsRow = document.createElement('div');
            actionsRow.className = 'property-actions-row';

            const addBtn = document.createElement('button');
            addBtn.className = 'property-action-btn primary';
            addBtn.innerHTML = '<span>➕ Add Slice Plane</span>';
            addBtn.addEventListener('click', () => {
                const targetModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
                const state = this.stateManager.getCurrentState();
                const defBounds = resolveSliceDomainBounds('xy', node, state, targetModel);
                const defOffset = (defBounds.min + defBounds.max) / 2.0;
                const updated = [...slices, { axis: 'xy', offset: defOffset, enabled: true, colormap: 'rainbow', opacity: 1.0, quantity: 'pressure' }];
                this.stateManager.updateNodeParametersInPlace(node.id, { slices: updated });
                (window as any).transportController?.onSliceConfigChange?.(updated);
                this.stateManager.setSelectedSliceIndex(updated.length - 1);
                this.render(true);
            });

            actionsRow.appendChild(addBtn);
            content.appendChild(actionsRow);

            sliceAccordion.appendChild(content);
        }
        container.appendChild(sliceAccordion);
    }

    private renderDisplayTab(container: HTMLElement, node: Node): void {
        const selectedSliceIdx = this.stateManager.getSelectedSliceIndex();
        if (selectedSliceIdx !== null && (node.type === 'Telemetry3DViewport' || isDomainMesh3DNode(node.type))) {
            this.renderSingleSliceDisplay(container, node, selectedSliceIdx);
            return;
        }

        if (node.type === 'Telemetry3DViewport') {
            this.renderViewportDisplay(container, node);
        } else if (node.type === 'MPMObject3D' || node.type === 'MPMDomain3D' || node.type === 'MPMObject2D' || node.type === 'MPMDomain2D' || node.type === 'SPHObject3D' || node.type === 'SPHDomain3D') {
            this.renderMPMDisplay(container, node);
        } else if (node.type === 'FEMObject3D' || node.type === 'FEMDomain3D' || node.type === 'LSDynaImporter3D') {
            this.renderFEMDisplay(container, node);
        } else if (node.type === 'FEMBeam3D') {
            this.renderFEMBeamDisplay(container, node);
        } else if (node.type === 'FEMRebar3D') {
            this.renderFEMRebarDisplay(container, node);
        } else if (node.type === 'STLGeometry') {
            this.renderSTLDisplay(container, node);
        } else if (node.type === 'Obstacle3D' || node.type === 'Obstacle' || node.type === 'PrimitiveGeometry3D') {
            this.renderObstacleDisplay(container, node);
        } else if (['Charge1D', 'Charge2D', 'Charge3D', 'ExplosiveMaterial'].includes(node.type)) {
            this.renderChargeDisplay(container, node);
        } else if (['DetonatorLocation', 'DetonatorLocation3D', 'DetonationPoint', 'TriggerLocation', 'TriggerLocation3D'].includes(node.type)) {
            this.renderDetonatorDisplay(container, node);
        } else if (node.type === 'DomainMesh' || isDomainMesh2DNode(node.type) || isDomainMesh3DNode(node.type)) {
            this.renderDomainMeshDisplay(container, node);
        } else if (['VirtualGauges3D', 'VirtualGauge', 'VirtualGaugeArray'].includes(node.type)) {
            this.renderVirtualGaugesDisplay(container, node);
        } else {
            this.renderGenericDisplay(container, node);
        }
    }

    private renderViewportDisplay(container: HTMLElement, node: Node): void {
        // Accordion 1: Scene Layers & Object Visibility
        const { accordion: layersAcc, content: layersContent } = this.buildAccordion(`vp_layers_${node.id}`, 'Scene Layers & Object Visibility');
        if (layersContent) {
            const table = document.createElement('table');
            table.className = 'property-table';

            const addLayerRow = (label: string, key: string, defVal: boolean = true) => {
                const checked = node.parameters[key] !== undefined ? parseParamBool(node.parameters[key], defVal) : defVal;
                table.appendChild(this.createTableRow(label, this.createCheckbox(checked, (val) => {
                    this.updateDisplayParam(node, key, val);
                })));
            };

            addLayerRow('Slice Planes', 'show_slices', true);
            addLayerRow('Computational Grid', 'show_grid', true);
            addLayerRow('Domain Bounding Box', 'show_grid_box', true);
            addLayerRow('Grid Cell Edges', 'grid_meshlines', false);

            const gridOp = node.parameters.grid_opacity !== undefined ? Number(node.parameters.grid_opacity) : 1.0;
            table.appendChild(this.createTableRow('Grid Opacity', this.createSlider(0.0, 1.0, 0.05, gridOp, (val) => {
                this.updateDisplayParam(node, 'grid_opacity', val);
            })));

            addLayerRow('MPM Particles', 'showMPMParticles', true);
            addLayerRow('FEM Structural Mesh', 'showFEMMesh', true);
            addLayerRow('Embedded Rebar', 'showRebar', true);
            addLayerRow('Beam Framework', 'showBeams', true);
            addLayerRow('CAD STL Obstacles', 'show_stl', true);
            addLayerRow('CSG Obstacles', 'show_obstacles', true);
            addLayerRow('Explosive Charge', 'show_charge', true);
            addLayerRow('Detonation Points', 'show_detonators', true);
            addLayerRow('Virtual Gauges', 'show_gauges', true);

            layersContent.appendChild(table);
        }
        container.appendChild(layersAcc);

        // Accordion 2: Global Shading & Ambient Occlusion (SSAO)
        const { accordion: shadeAcc, content: shadeContent } = this.buildAccordion(`vp_shade_${node.id}`, 'Global Shading & Ambient Occlusion (SSAO)');
        if (shadeContent) {
            const table = document.createElement('table');
            table.className = 'property-table';

            const lighting = node.parameters.lightingEnabled !== false;
            table.appendChild(this.createTableRow('Direct Lighting', this.createCheckbox(lighting, (val) => {
                this.updateDisplayParam(node, 'lightingEnabled', val);
            })));

            const ao = node.parameters.aoEnabled !== false;
            table.appendChild(this.createTableRow('Ambient Occlusion (SSAO)', this.createCheckbox(ao, (val) => {
                this.updateDisplayParam(node, 'aoEnabled', val);
            })));

            const radius = node.parameters.aoRadius !== undefined ? Number(node.parameters.aoRadius) : 0.15;
            table.appendChild(this.createTableRow('AO Radius [m]', this.createSlider(0.01, 1.0, 0.01, radius, (val) => {
                this.updateDisplayParam(node, 'aoRadius', val);
            })));

            const intensity = node.parameters.aoIntensity !== undefined ? Number(node.parameters.aoIntensity) : 1.0;
            table.appendChild(this.createTableRow('AO Intensity', this.createSlider(0.0, 3.0, 0.05, intensity, (val) => {
                this.updateDisplayParam(node, 'aoIntensity', val);
            })));

            const impostor = node.parameters.aoSphereImpostor !== false;
            table.appendChild(this.createTableRow('Impostor Spheres AO', this.createCheckbox(impostor, (val) => {
                this.updateDisplayParam(node, 'aoSphereImpostor', val);
            })));

            shadeContent.appendChild(table);
        }
        container.appendChild(shadeAcc);

        // Accordion 3: Viewport Refresh & Performance
        const { accordion: perfAcc, content: perfContent } = this.buildAccordion(`vp_perf_${node.id}`, 'Performance & Legend Overlays');
        if (perfContent) {
            const table = document.createElement('table');
            table.className = 'property-table';

            const fpsOptions = [
                { value: '60', label: '60 Hz (Smooth)' },
                { value: '30', label: '30 Hz (Balanced)' },
                { value: '10', label: '10 Hz (Low Load)' },
                { value: '5', label: '5 Hz' },
                { value: '2', label: '2 Hz' },
                { value: '1', label: '1 Hz' }
            ];
            const curRate = Number(node.parameters.refresh_rate ?? node.parameters.viewport_refresh_rate ?? 0.5);
            const curHz = StateManager.rateToFps(curRate);
            const curFps = String(curHz);
            table.appendChild(this.createTableRow('Refresh Rate', this.createDropdown(fpsOptions, curFps, (val) => {
                const hz = Number(val);
                const rateSec = Number((1.0 / hz).toFixed(4));
                this.updateDisplayParam(node, 'viewport_refresh_rate', rateSec);
                this.updateDisplayParam(node, 'refresh_rate', rateSec);
                this.updateDisplayParam(node, 'fps', hz);
            })));

            const showCbar = node.parameters.show_color_bar !== false;
            table.appendChild(this.createTableRow('Scalar Colorbar Legend', this.createCheckbox(showCbar, (val) => {
                this.updateDisplayParam(node, 'show_color_bar', val);
            })));

            perfContent.appendChild(table);
        }
        container.appendChild(perfAcc);

        // Accordion 4: Slices Overview
        this.renderSlicesOverviewSection(container, node);

        const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
        const hasMPM = owningModel?.nodes.some((n: any) => n.type.startsWith('MPM') || n.type.startsWith('SPH')) || node.parameters.showMPMParticles !== undefined || node.parameters.mpmParticleDiameter !== undefined;
        if (hasMPM) {
            this.renderMPMDisplay(container, node);
        }
        const hasFEM = owningModel?.nodes.some((n: any) => n.type.startsWith('FEM') || n.type === 'LSDynaImporter3D');
        if (hasFEM) {
            this.renderFEMDisplay(container, node);
        }
    }

    private calculateAutoParticleDiameter(node?: Node): number {
        const state = this.stateManager.getCurrentState();
        if (!state) return 0.005;
        const owningModel = node ? (this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel()) : this.stateManager.getActiveModel();
        const nodes = owningModel ? owningModel.nodes : state.nodes;
        const mpmMesh = nodes.find((n: any) => isDomainMesh3DNode(n.type) || n.type === 'DomainMesh' || n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain');
        const mpmDomain = nodes.find((n: any) => n.type === 'MPMDomain3D' || n.type === 'SPHDomain3D' || n.type === 'MarineHarbourDomain');
        if (mpmDomain?.type === 'SPHDomain3D' && Number(mpmDomain.parameters['particle_spacing'] ?? 0) > 0) {
            return Number(mpmDomain.parameters['particle_spacing']) * 0.8;
        }
        const xmin = Number(mpmMesh?.parameters['xmin'] ?? mpmMesh?.parameters['x_min'] ?? 0);
        const xmax = Number(mpmMesh?.parameters['xmax'] ?? mpmMesh?.parameters['x_max'] ?? 1);
        const nx = Number(mpmMesh?.parameters['nx'] ?? 0);
        let cellSize = 0.001;
        if (nx > 0 && xmax > xmin) {
            cellSize = (xmax - xmin) / nx;
        } else {
            cellSize = Number(mpmMesh?.parameters['cell_size'] ?? mpmMesh?.parameters['dx'] ?? (mpmDomain?.type === 'SPHDomain3D' ? 0.02 : 0.001));
        }
        const mpmObjects = nodes.filter((n: any) => n.type === 'MPMObject3D' || n.type === 'SPHObject3D');
        let maxPpc = Number(mpmDomain?.parameters['nearfield_ppc'] ?? mpmDomain?.parameters['ppc'] ?? mpmMesh?.parameters['ppc'] ?? 8);
        for (const obj of mpmObjects) {
            if (obj.parameters['ppc'] != null) {
                maxPpc = Math.max(maxPpc, Number(obj.parameters['ppc']));
            }
        }
        const pPerDim = Math.max(1, Math.round(Math.cbrt(maxPpc)));
        return (cellSize / pPerDim) * 0.8;
    }

    private formatSIDiameter(d: number): string {
        if (!isFinite(d) || d <= 0) return '0 m';
        if (d >= 0.01) return `${d.toFixed(3)} m`;
        if (d >= 0.001) return `${d.toFixed(4).replace(/0+$/, '')} m`;
        if (d >= 0.00001) return `${d.toFixed(6).replace(/0+$/, '')} m`;
        return `${d.toExponential(2)} m`;
    }

    private renderMPMDisplay(container: HTMLElement, node: Node): void {
        const vpNode = this.getActiveViewportNode(node);
        const p = { ...vpNode?.parameters, ...node.parameters };
        const isSphNode = node.type === 'SPHDomain3D' || node.type === 'SPHObject3D';

        // Accordion 1: Visual Representation
        const { accordion: visAcc, content: visContent } = this.buildAccordion(`mpm_vis_${node.id}`, isSphNode ? 'γ-SPH Particle Point Cloud Visuals' : 'MPM Particle Point Cloud Visuals');
        if (visContent) {
            const table = document.createElement('table');
            table.className = 'property-table';

            const isDomain = (node.type === 'MPMDomain3D' || node.type === 'MPMDomain2D' || node.type === 'SPHDomain3D');
            const isVisible = isDomain
                ? (p.showMPMParticles !== false)
                : (node.parameters.visible !== false && !node.parameters.hidden);
            table.appendChild(this.createTableRow(isDomain ? (isSphNode ? 'All SPH Particles Layer' : 'All MPM Particles Layer') : 'Active in Viewport', this.createCheckbox(isVisible, (val) => {
                this.stateManager.updateNodeParametersInPlace(node.id, { visible: val, hidden: !val });
                this.updateDisplayParam(node, 'showMPMParticles', val);
            })));

            const styleOptions = [
                { value: 'auto', label: 'Auto (Adaptive Billboard / Hardware Points)' },
                { value: 'spheres', label: 'Billboard Spheres (Raytraced Spherical Curvature)' },
                { value: 'points', label: 'Fast Hardware Points (Wireframe / Points)' }
            ];
            const curRenderMode = p.mpmParticleRenderMode || (p.mpmParticleWireframe ? 'points' : 'auto');
            table.appendChild(this.createTableRow('Rendering Style', this.createDropdown(styleOptions, curRenderMode, (val) => {
                this.updateDisplayParam(node, 'mpmParticleRenderMode', val);
                this.updateDisplayParam(node, 'mpmParticleWireframe', val === 'points');
            })));

            const rawDiam = p.mpmParticleDiameter !== undefined ? Number(p.mpmParticleDiameter) : 0.005;
            const isPhysical = rawDiam > 0;
            const curMode = isPhysical ? 'physical' : 'pixels';
            const modeOptions = [
                { value: 'physical', label: 'Physical Diameter (SI: Meters)' },
                { value: 'pixels', label: 'Fixed Screen Pixels (Point Cloud)' }
            ];

            const modeDropdownRow = this.createTableRow('Sizing Mode', this.createDropdown(modeOptions, curMode, (newMode) => {
                if (newMode === 'physical') {
                    const fallbackD = this.calculateAutoParticleDiameter(node);
                    this.updateDisplayParam(node, 'mpmParticleDiameter', fallbackD);
                } else {
                    this.updateDisplayParam(node, 'mpmParticleDiameter', 0);
                    if (!p.mpmParticleSize || p.mpmParticleSize <= 0) {
                        this.updateDisplayParam(node, 'mpmParticleSize', 4.0);
                    }
                }
                this.render(false);
            }));
            table.appendChild(modeDropdownRow);

            if (isPhysical) {
                // Physical SI Diameter Controls
                const autoD = this.calculateAutoParticleDiameter(node);
                const curD = rawDiam > 0 ? rawDiam : autoD;

                const diamContainer = document.createElement('div');
                diamContainer.style.display = 'flex';
                diamContainer.style.flexDirection = 'column';
                diamContainer.style.gap = '6px';
                diamContainer.style.width = '100%';

                const numAndDefRow = document.createElement('div');
                numAndDefRow.style.display = 'flex';
                numAndDefRow.style.gap = '4px';
                numAndDefRow.style.alignItems = 'center';

                const numInput = document.createElement('input');
                numInput.type = 'number';
                numInput.className = 'property-input';
                numInput.step = '0.0001';
                numInput.min = '0.00001';
                numInput.max = '1.0';
                numInput.value = String(curD);
                numInput.style.flex = '1';
                numInput.style.padding = '3px 6px';
                numInput.style.fontSize = '11px';

                const defBtn = document.createElement('button');
                defBtn.textContent = `⚡ Mesh Spacing (${this.formatSIDiameter(autoD)})`;
                defBtn.className = 'property-action-btn secondary';
                defBtn.style.padding = '3px 8px';
                defBtn.style.fontSize = '10px';
                defBtn.style.color = '#38bdf8';
                defBtn.style.borderColor = 'rgba(56, 189, 248, 0.4)';
                defBtn.title = 'Set diameter to non-overlapping spacing from initial mesh (Δx / ∛ppc)';

                numAndDefRow.appendChild(numInput);
                numAndDefRow.appendChild(defBtn);
                diamContainer.appendChild(numAndDefRow);

                const sliderRow = document.createElement('div');
                sliderRow.style.display = 'flex';
                sliderRow.style.alignItems = 'center';
                sliderRow.style.gap = '8px';

                const slider = document.createElement('input');
                slider.type = 'range';
                slider.className = 'property-slider';
                slider.min = '0.0001';
                slider.max = '0.0500';
                slider.step = '0.0001';
                slider.value = String(Math.max(0.0001, Math.min(0.0500, curD)));
                slider.style.flex = '1';

                const sliderValLabel = document.createElement('span');
                sliderValLabel.style.fontSize = '10px';
                sliderValLabel.style.color = '#38bdf8';
                sliderValLabel.style.fontFamily = 'monospace';
                sliderValLabel.style.minWidth = '52px';
                sliderValLabel.style.textAlign = 'right';
                sliderValLabel.textContent = this.formatSIDiameter(curD);

                sliderRow.appendChild(slider);
                sliderRow.appendChild(sliderValLabel);
                diamContainer.appendChild(sliderRow);

                const applyDiam = (val: number) => {
                    const clampedVal = Math.max(0.00001, val);
                    numInput.value = String(clampedVal);
                    slider.value = String(Math.max(0.0001, Math.min(0.0500, clampedVal)));
                    sliderValLabel.textContent = this.formatSIDiameter(clampedVal);
                    this.updateDisplayParam(node, 'mpmParticleDiameter', clampedVal);
                };

                numInput.addEventListener('change', () => {
                    const parsed = parseFloat(numInput.value);
                    if (isFinite(parsed) && parsed > 0) applyDiam(parsed);
                });
                numInput.addEventListener('keydown', (ev) => {
                    if (ev.key === 'Enter') {
                        const parsed = parseFloat(numInput.value);
                        if (isFinite(parsed) && parsed > 0) applyDiam(parsed);
                    }
                });
                slider.addEventListener('input', () => {
                    const parsed = parseFloat(slider.value);
                    if (isFinite(parsed) && parsed > 0) applyDiam(parsed);
                });
                defBtn.addEventListener('click', (ev) => {
                    ev.preventDefault();
                    applyDiam(autoD);
                });

                // SI Presets Row
                const presetsRow = document.createElement('div');
                presetsRow.style.display = 'flex';
                presetsRow.style.flexWrap = 'wrap';
                presetsRow.style.gap = '3px';
                presetsRow.style.marginTop = '2px';

                const siPresets = [
                    { label: '0.5mm', val: 0.0005 },
                    { label: '1mm', val: 0.001 },
                    { label: '2mm', val: 0.002 },
                    { label: '3mm', val: 0.003 },
                    { label: '5mm', val: 0.005 },
                    { label: '8mm', val: 0.008 },
                    { label: '10mm', val: 0.010 },
                    { label: '15mm', val: 0.015 },
                    { label: '20mm', val: 0.020 },
                    { label: '30mm', val: 0.030 },
                    { label: '50mm', val: 0.050 }
                ];
                siPresets.forEach(preset => {
                    const chip = document.createElement('button');
                    chip.textContent = preset.label;
                    chip.className = 'property-action-btn secondary';
                    chip.style.padding = '2px 5px';
                    chip.style.fontSize = '9px';
                    chip.style.borderRadius = '3px';
                    chip.style.cursor = 'pointer';
                    chip.addEventListener('click', (ev) => {
                        ev.preventDefault();
                        applyDiam(preset.val);
                    });
                    presetsRow.appendChild(chip);
                });
                diamContainer.appendChild(presetsRow);

                table.appendChild(this.createTableRow('Particle Diameter [m]', diamContainer));
            } else {
                // Screen Space Pixels Controls
                const curPx = p.mpmParticleSize !== undefined ? Number(p.mpmParticleSize) : 4.0;

                const pxContainer = document.createElement('div');
                pxContainer.style.display = 'flex';
                pxContainer.style.flexDirection = 'column';
                pxContainer.style.gap = '6px';
                pxContainer.style.width = '100%';

                const pxSliderRow = document.createElement('div');
                pxSliderRow.style.display = 'flex';
                pxSliderRow.style.alignItems = 'center';
                pxSliderRow.style.gap = '8px';

                const pxSlider = document.createElement('input');
                pxSlider.type = 'range';
                pxSlider.className = 'property-slider';
                pxSlider.min = '1';
                pxSlider.max = '64';
                pxSlider.step = '1';
                pxSlider.value = String(curPx);
                pxSlider.style.flex = '1';

                const pxValLabel = document.createElement('span');
                pxValLabel.style.fontSize = '10px';
                pxValLabel.style.color = '#38bdf8';
                pxValLabel.style.fontFamily = 'monospace';
                pxValLabel.style.minWidth = '38px';
                pxValLabel.style.textAlign = 'right';
                pxValLabel.textContent = `${curPx}px`;

                pxSliderRow.appendChild(pxSlider);
                pxSliderRow.appendChild(pxValLabel);
                pxContainer.appendChild(pxSliderRow);

                const applyPx = (sz: number) => {
                    const clamped = Math.max(1, Math.min(64, Math.round(sz)));
                    pxSlider.value = String(clamped);
                    pxValLabel.textContent = `${clamped}px`;
                    this.updateDisplayParam(node, 'mpmParticleDiameter', 0);
                    this.updateDisplayParam(node, 'mpmParticleSize', clamped);
                };

                pxSlider.addEventListener('input', () => {
                    const parsed = parseFloat(pxSlider.value);
                    if (isFinite(parsed) && parsed > 0) applyPx(parsed);
                });

                const pxPresetsRow = document.createElement('div');
                pxPresetsRow.style.display = 'flex';
                pxPresetsRow.style.flexWrap = 'wrap';
                pxPresetsRow.style.gap = '3px';
                [1, 2, 3, 4, 6, 8, 10, 16, 24, 32].forEach(sz => {
                    const chip = document.createElement('button');
                    chip.textContent = `${sz}px`;
                    chip.className = 'property-action-btn secondary';
                    chip.style.padding = '2px 6px';
                    chip.style.fontSize = '9px';
                    chip.style.borderRadius = '3px';
                    chip.style.cursor = 'pointer';
                    chip.addEventListener('click', (ev) => {
                        ev.preventDefault();
                        applyPx(sz);
                    });
                    pxPresetsRow.appendChild(chip);
                });
                pxContainer.appendChild(pxPresetsRow);

                table.appendChild(this.createTableRow('Point Size [px]', pxContainer));
            }

            const opacity = p.mpmParticleOpacity !== undefined ? Number(p.mpmParticleOpacity) : 1.0;
            table.appendChild(this.createTableRow('Particle Opacity', this.createSlider(0.0, 1.0, 0.05, opacity, (val) => {
                this.updateDisplayParam(node, 'mpmParticleOpacity', val);
            })));

            visContent.appendChild(table);
        }
        container.appendChild(visAcc);

        // Accordion 2: Scalar Field & Colormapping
        const { accordion: fieldAcc, content: fieldContent } = this.buildAccordion(`mpm_field_${node.id}`, 'Scalar Field & Colormapping');
        if (fieldContent) {
            const table = document.createElement('table');
            table.className = 'property-table';

            const quantities = ['vonMises', 'plastic_strain', 'damage', 'velocity', 'density', 'pressure', 'energy', 'cluster_id', 'failure_flag'];
            const curQty = p.mpmParticleQuantity || 'vonMises';
            table.appendChild(this.createTableRow('Visualized Quantity', this.createDropdown(quantities, curQty, (val) => {
                this.updateDisplayParam(node, 'mpmParticleQuantity', val);
            })));

            const colormaps = ['rainbow', 'rainbow-blended-white', 'viridis', 'plasma', 'turbo', 'jet', 'coolwarm', 'inferno', 'cividis', 'grayscale'];
            const curCmap = p.mpmParticleColormap || 'rainbow';
            table.appendChild(this.createTableRow('Colormap Palette', this.createDropdown(colormaps, curCmap, (val) => {
                this.updateDisplayParam(node, 'mpmParticleColormap', val);
            })));

            const autoRange = p.mpmParticleAutoScale !== false;
            table.appendChild(this.createTableRow('Auto Dynamic Range', this.createCheckbox(autoRange, (val) => {
                this.updateDisplayParam(node, 'mpmParticleAutoScale', val);
            })));

            table.appendChild(this.createTableRow('Min Scalar Value', this.createNumberInput(p.mpmParticleMinVal !== undefined ? Number(p.mpmParticleMinVal) : 0, (val) => {
                this.updateDisplayParam(node, 'mpmParticleMinVal', val);
            })));
            table.appendChild(this.createTableRow('Max Scalar Value', this.createNumberInput(p.mpmParticleMaxVal !== undefined ? Number(p.mpmParticleMaxVal) : 500000000, (val) => {
                this.updateDisplayParam(node, 'mpmParticleMaxVal', val);
            })));

            const logScale = p.mpmParticleLogScale === true;
            table.appendChild(this.createTableRow('Logarithmic Scale', this.createCheckbox(logScale, (val) => {
                this.updateDisplayParam(node, 'mpmParticleLogScale', val);
            })));

            const showCbar = p.mpmParticleShowColorbar !== false;
            table.appendChild(this.createTableRow('Show Colorbar Legend', this.createCheckbox(showCbar, (val) => {
                this.updateDisplayParam(node, 'mpmParticleShowColorbar', val);
            })));

            const mpmLevels = p.mpmContourLevels !== undefined ? Number(p.mpmContourLevels) : 0;
            table.appendChild(this.createTableRow('Contour Levels (Bands)', this.createSlider(0, 32, 1, mpmLevels, (val) => {
                this.updateDisplayParam(node, 'mpmContourLevels', val);
                if (val <= 1) this.updateDisplayParam(node, 'mpmSmoothContours', true);
            })));

            const mpmSmooth = p.mpmSmoothContours !== false && mpmLevels <= 1;
            table.appendChild(this.createTableRow('Smooth Contours', this.createCheckbox(mpmSmooth, (val) => {
                this.updateDisplayParam(node, 'mpmSmoothContours', val);
                if (val) this.updateDisplayParam(node, 'mpmContourLevels', 0);
            })));

            const state = this.stateManager.getCurrentState();
            const mpmCounts = resolveMPMCounts(node, state ?? undefined);
            table.appendChild(this.createStatRow('Visualized Particles', `~${mpmCounts.estParticles?.toLocaleString()} pts`, '#c084fc'));

            fieldContent.appendChild(table);
        }
        container.appendChild(fieldAcc);
    }

    private renderFEMDisplay(container: HTMLElement, node: Node): void {
        const vpNode = this.getActiveViewportNode(node);
        const p = { ...vpNode?.parameters, ...node.parameters };

        const setupBox = document.createElement('div');
        setupBox.style.padding = '8px 12px';
        setupBox.style.marginBottom = '6px';
        const setupBtn = document.createElement('button');
        setupBtn.className = 'property-action-btn primary';
        setupBtn.style.width = '100%';
        setupBtn.style.padding = '7px 10px';
        setupBtn.style.fontWeight = 'bold';
        setupBtn.style.fontSize = '11px';
        setupBtn.style.display = 'flex';
        setupBtn.style.alignItems = 'center';
        setupBtn.style.justifyContent = 'center';
        setupBtn.style.gap = '6px';
        setupBtn.innerHTML = '<span>⚡ Open FEM Model Setup...</span>';
        setupBtn.title = 'Open interactive 3D assembly window to edit components, sets, materials, boundary conditions, and contacts';
        setupBtn.onclick = () => {
            const targetModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
            if (targetModel) {
                new FEMSetupModal(this.stateManager, node, targetModel, () => {
                    this.render(true);
                });
            }
        };
        setupBox.appendChild(setupBtn);
        container.appendChild(setupBox);

        // Accordion 1: Representation
        const { accordion: visAcc, content: visContent } = this.buildAccordion(`fem_vis_${node.id}`, 'FEM Structural Mesh Representation');
        if (visContent) {
            const table = document.createElement('table');
            table.className = 'property-table';

            const isDomain = (node.type === 'FEMDomain3D');
            const isVisible = isDomain
                ? (p.showFEMMesh !== false)
                : (node.parameters.visible !== false && !node.parameters.hidden);
            table.appendChild(this.createTableRow(isDomain ? 'All FEM Mesh Layer' : 'Active in Viewport', this.createCheckbox(isVisible, (val) => {
                this.stateManager.updateNodeParametersInPlace(node.id, { visible: val, hidden: !val });
                this.updateDisplayParam(node, 'showFEMMesh', val);
            })));

            const solid = p.femSolid !== false;
            table.appendChild(this.createTableRow('Solid Element Faces', this.createCheckbox(solid, (val) => {
                this.updateDisplayParam(node, 'femSolid', val);
            })));

            const wireframe = p.femWireframe !== false;
            table.appendChild(this.createTableRow('Wireframe Mesh Edges', this.createCheckbox(wireframe, (val) => {
                this.updateDisplayParam(node, 'femWireframe', val);
            })));

            const lighting = p.femLighting !== false;
            table.appendChild(this.createTableRow('Direct Surface Lighting', this.createCheckbox(lighting, (val) => {
                this.updateDisplayParam(node, 'femLighting', val);
            })));

            const opacity = p.femOpacity !== undefined ? Number(p.femOpacity) : 1.0;
            table.appendChild(this.createTableRow('Mesh Opacity', this.createSlider(0.0, 1.0, 0.05, opacity, (val) => {
                this.updateDisplayParam(node, 'femOpacity', val);
            })));

            visContent.appendChild(table);
        }
        container.appendChild(visAcc);

        // Accordion 2: Scalar Field & Colormapping
        const { accordion: fieldAcc, content: fieldContent } = this.buildAccordion(`fem_field_${node.id}`, 'Structural Field & Colormapping');
        if (fieldContent) {
            const table = document.createElement('table');
            table.className = 'property-table';

            const quantities = ['vonMises', 'plasticStrain', 'pressure', 'velocity', 'damage'];
            const curQty = p.femQuantity || 'vonMises';
            table.appendChild(this.createTableRow('Visualized Quantity', this.createDropdown(quantities, curQty, (val) => {
                this.updateDisplayParam(node, 'femQuantity', val);
            })));

            const colormaps = ['rainbow', 'rainbow-blended-white', 'viridis', 'plasma', 'turbo', 'jet', 'coolwarm', 'inferno', 'cividis', 'grayscale'];
            const curCmap = p.femColormap || 'rainbow';
            table.appendChild(this.createTableRow('Colormap Palette', this.createDropdown(colormaps, curCmap, (val) => {
                this.updateDisplayParam(node, 'femColormap', val);
            })));

            const autoRange = p.femAutoScale !== false;
            table.appendChild(this.createTableRow('Auto Dynamic Range', this.createCheckbox(autoRange, (val) => {
                this.updateDisplayParam(node, 'femAutoScale', val);
            })));

            table.appendChild(this.createTableRow('Min Scalar Value', this.createNumberInput(p.femMinVal !== undefined ? Number(p.femMinVal) : 0, (val) => {
                this.updateDisplayParam(node, 'femMinVal', val);
            })));
            table.appendChild(this.createTableRow('Max Scalar Value', this.createNumberInput(p.femMaxVal !== undefined ? Number(p.femMaxVal) : 500000000, (val) => {
                this.updateDisplayParam(node, 'femMaxVal', val);
            })));

            const logScale = p.femLogScale === true;
            table.appendChild(this.createTableRow('Logarithmic Scale', this.createCheckbox(logScale, (val) => {
                this.updateDisplayParam(node, 'femLogScale', val);
            })));

            const showCbar = p.femShowColorbar !== false;
            table.appendChild(this.createTableRow('Show Colorbar Legend', this.createCheckbox(showCbar, (val) => {
                this.updateDisplayParam(node, 'femShowColorbar', val);
            })));

            const contourLevels = p.femContourLevels !== undefined ? Number(p.femContourLevels) : 0;
            table.appendChild(this.createTableRow('Contour Levels (Bands)', this.createSlider(0, 32, 1, contourLevels, (val) => {
                this.updateDisplayParam(node, 'femContourLevels', val);
                if (val <= 1) this.updateDisplayParam(node, 'femSmoothContours', true);
            })));

            const femSmooth = p.femSmoothContours !== false && contourLevels <= 1;
            table.appendChild(this.createTableRow('Smooth Contours', this.createCheckbox(femSmooth, (val) => {
                this.updateDisplayParam(node, 'femSmoothContours', val);
                if (val) this.updateDisplayParam(node, 'femContourLevels', 0);
            })));

            const state = this.stateManager.getCurrentState();
            const femCounts = resolveFEMCounts(node, state ?? undefined);
            table.appendChild(this.createStatRow('Visualized Elements', `${femCounts.numElements.toLocaleString()} elements`, '#4ade80'));

            fieldContent.appendChild(table);
        }
        container.appendChild(fieldAcc);
    }

    private renderFEMBeamDisplay(container: HTMLElement, node: Node): void {
        const vpNode = this.getActiveViewportNode(node);
        const p = { ...vpNode?.parameters, ...node.parameters };

        const { accordion: visAcc, content: visContent } = this.buildAccordion(`beam_vis_${node.id}`, 'Structural Beam Framework');
        if (visContent) {
            const table = document.createElement('table');
            table.className = 'property-table';

            const isVisible = node.parameters.visible !== false && !node.parameters.hidden;
            table.appendChild(this.createTableRow('Active in Viewport', this.createCheckbox(isVisible, (val) => {
                this.stateManager.updateNodeParametersInPlace(node.id, { visible: val, hidden: !val });
                this.updateDisplayParam(node, 'showBeams', val);
            })));

            const solid = p.beamSolid !== false;
            table.appendChild(this.createTableRow('Solid 3D Tubes', this.createCheckbox(solid, (val) => {
                this.updateDisplayParam(node, 'beamSolid', val);
            })));

            const wireframe = p.beamWireframe !== false;
            table.appendChild(this.createTableRow('Centerline Wireframe', this.createCheckbox(wireframe, (val) => {
                this.updateDisplayParam(node, 'beamWireframe', val);
            })));

            const rad = p.beamRadius !== undefined ? Number(p.beamRadius) : 0.008;
            table.appendChild(this.createTableRow('Tube Radius [m]', this.createPrecisionFloatInput(rad, 0.001, 0.2, 0.001, (val) => {
                this.updateDisplayParam(node, 'beamRadius', val);
            })));

            const opacity = p.beamOpacity !== undefined ? Number(p.beamOpacity) : 1.0;
            table.appendChild(this.createTableRow('Beam Opacity', this.createSlider(0.0, 1.0, 0.05, opacity, (val) => {
                this.updateDisplayParam(node, 'beamOpacity', val);
            })));

            const quantities = ['plasticStrain', 'axialForce', 'bendingMoment', 'vonMises'];
            const curQty = p.beamQuantity || 'plasticStrain';
            table.appendChild(this.createTableRow('Visualized Quantity', this.createDropdown(quantities, curQty, (val) => {
                this.updateDisplayParam(node, 'beamQuantity', val);
            })));

            const colormaps = ['rainbow', 'rainbow-blended-white', 'viridis', 'plasma', 'turbo', 'jet', 'coolwarm', 'inferno', 'cividis', 'grayscale'];
            const curCmap = p.beamColormap || 'rainbow';
            table.appendChild(this.createTableRow('Colormap Palette', this.createDropdown(colormaps, curCmap, (val) => {
                this.updateDisplayParam(node, 'beamColormap', val);
            })));

            const beamLevels = p.beamContourLevels !== undefined ? Number(p.beamContourLevels) : 0;
            table.appendChild(this.createTableRow('Contour Levels (Bands)', this.createSlider(0, 32, 1, beamLevels, (val) => {
                this.updateDisplayParam(node, 'beamContourLevels', val);
                if (val <= 1) this.updateDisplayParam(node, 'beamSmoothContours', true);
            })));

            const beamSmooth = p.beamSmoothContours !== false && beamLevels <= 1;
            table.appendChild(this.createTableRow('Smooth Contours', this.createCheckbox(beamSmooth, (val) => {
                this.updateDisplayParam(node, 'beamSmoothContours', val);
                if (val) this.updateDisplayParam(node, 'beamContourLevels', 0);
            })));

            visContent.appendChild(table);
        }
        container.appendChild(visAcc);
    }

    private renderFEMRebarDisplay(container: HTMLElement, node: Node): void {
        const vpNode = this.getActiveViewportNode(node);
        const p = { ...vpNode?.parameters, ...node.parameters };

        const { accordion: visAcc, content: visContent } = this.buildAccordion(`rebar_vis_${node.id}`, 'Embedded Rebar Strands');
        if (visContent) {
            const table = document.createElement('table');
            table.className = 'property-table';

            const isVisible = node.parameters.visible !== false && !node.parameters.hidden;
            table.appendChild(this.createTableRow('Active in Viewport', this.createCheckbox(isVisible, (val) => {
                this.stateManager.updateNodeParametersInPlace(node.id, { visible: val, hidden: !val });
                this.updateDisplayParam(node, 'showRebar', val);
            })));

            const solid = p.rebarSolid !== false;
            table.appendChild(this.createTableRow('Solid 3D Strands', this.createCheckbox(solid, (val) => {
                this.updateDisplayParam(node, 'rebarSolid', val);
            })));

            const wireframe = p.rebarWireframe !== false;
            table.appendChild(this.createTableRow('Centerline Wireframe', this.createCheckbox(wireframe, (val) => {
                this.updateDisplayParam(node, 'rebarWireframe', val);
            })));

            const rad = p.rebarRadius !== undefined ? Number(p.rebarRadius) : 0.008;
            table.appendChild(this.createTableRow('Strand Radius [m]', this.createPrecisionFloatInput(rad, 0.001, 0.1, 0.001, (val) => {
                this.updateDisplayParam(node, 'rebarRadius', val);
            })));

            const opacity = p.rebarOpacity !== undefined ? Number(p.rebarOpacity) : 1.0;
            table.appendChild(this.createTableRow('Rebar Opacity', this.createSlider(0.0, 1.0, 0.05, opacity, (val) => {
                this.updateDisplayParam(node, 'rebarOpacity', val);
            })));

            visContent.appendChild(table);
        }
        container.appendChild(visAcc);
    }

    private renderSTLDisplay(container: HTMLElement, node: Node): void {
        const vpNode = this.getActiveViewportNode(node);
        const p = { ...vpNode?.parameters, ...node.parameters };

        // Accordion 1: Geometry & Shading
        const { accordion: visAcc, content: visContent } = this.buildAccordion(`stl_vis_${node.id}`, 'CAD Geometry & Shading');
        if (visContent) {
            const table = document.createElement('table');
            table.className = 'property-table';

            const isVisible = node.parameters.visible !== false && !node.parameters.hidden;
            table.appendChild(this.createTableRow('Active in Viewport', this.createCheckbox(isVisible, (val) => {
                this.stateManager.updateNodeParametersInPlace(node.id, { visible: val, hidden: !val });
                this.updateDisplayParam(node, 'show_stl', val);
            })));

            const solid = p.stl_solids !== false && p.stlSolids !== false;
            table.appendChild(this.createTableRow('Solid CAD Faces', this.createCheckbox(solid, (val) => {
                this.updateDisplayParam(node, 'stl_solids', val);
                this.updateDisplayParam(node, 'stlSolids', val);
            })));

            const wireframe = p.stl_wireframe !== false && p.stlWireframe !== false;
            table.appendChild(this.createTableRow('Facet Wireframe Edges', this.createCheckbox(wireframe, (val) => {
                this.updateDisplayParam(node, 'stl_wireframe', val);
                this.updateDisplayParam(node, 'stlWireframe', val);
            })));

            const lighting = p.stl_lighting !== false && p.stlLighting !== false;
            table.appendChild(this.createTableRow('Direct Surface Lighting', this.createCheckbox(lighting, (val) => {
                this.updateDisplayParam(node, 'stl_lighting', val);
                this.updateDisplayParam(node, 'stlLighting', val);
            })));

            const opacity = p.stl_opacity !== undefined ? Number(p.stl_opacity) : 1.0;
            table.appendChild(this.createTableRow('Geometry Opacity', this.createSlider(0.0, 1.0, 0.05, opacity, (val) => {
                this.updateDisplayParam(node, 'stl_opacity', val);
            })));

            visContent.appendChild(table);
        }
        container.appendChild(visAcc);

        // Accordion 2: CFD Surface Results
        const { accordion: fieldAcc, content: fieldContent } = this.buildAccordion(`stl_field_${node.id}`, 'CFD Surface Sampling & Color Legend');
        if (fieldContent) {
            const table = document.createElement('table');
            table.className = 'property-table';

            const results = p.stl_show_results !== false && p.stlShowResults !== false;
            table.appendChild(this.createTableRow('Surface Results Sampling', this.createCheckbox(results, (val) => {
                this.updateDisplayParam(node, 'stl_show_results', val);
                this.updateDisplayParam(node, 'stlShowResults', val);
            })));

            const quantities = ['pressure', 'overpressure', 'impulse', 'density', 'velocity', 'Mach', 'temperature', 'afterburn_rate', 'fuel_density'];
            const curQty = p.stl_quantity || p.stlQuantity || 'pressure';
            table.appendChild(this.createTableRow('Sampled CFD Quantity', this.createDropdown(quantities, curQty, (val) => {
                this.updateDisplayParam(node, 'stl_quantity', val);
            })));

            const colormaps = ['rainbow', 'rainbow-blended-white', 'viridis', 'plasma', 'turbo', 'jet', 'coolwarm', 'inferno', 'cividis', 'grayscale'];
            const curCmap = p.stl_colormap || p.stlColormap || 'rainbow';
            table.appendChild(this.createTableRow('Colormap Palette', this.createDropdown(colormaps, curCmap, (val) => {
                this.updateDisplayParam(node, 'stl_colormap', val);
            })));

            const autoRange = p.stl_auto_scale !== false && p.stlAutoScale !== false;
            table.appendChild(this.createTableRow('Auto Dynamic Range', this.createCheckbox(autoRange, (val) => {
                this.updateDisplayParam(node, 'stl_auto_scale', val);
            })));

            table.appendChild(this.createTableRow('Min Scalar Value', this.createNumberInput(p.stl_min_val !== undefined ? Number(p.stl_min_val) : 0, (val) => {
                this.updateDisplayParam(node, 'stl_min_val', val);
            })));
            table.appendChild(this.createTableRow('Max Scalar Value', this.createNumberInput(p.stl_max_val !== undefined ? Number(p.stl_max_val) : 1000000, (val) => {
                this.updateDisplayParam(node, 'stl_max_val', val);
            })));

            const logScale = p.stl_log_scale === true || p.stlLogScale === true;
            table.appendChild(this.createTableRow('Logarithmic Scale', this.createCheckbox(logScale, (val) => {
                this.updateDisplayParam(node, 'stl_log_scale', val);
            })));

            const showCbar = p.stl_show_colorbar !== false && p.stlShowColorbar !== false;
            table.appendChild(this.createTableRow('Show Colorbar Legend', this.createCheckbox(showCbar, (val) => {
                this.updateDisplayParam(node, 'stl_show_colorbar', val);
            })));

            const state = this.stateManager.getCurrentState();
            const geomCounts = resolveGeometryCounts(node, state ?? undefined);
            table.appendChild(this.createStatRow('Visualized Triangles', `${(geomCounts.triangleCount ?? 0).toLocaleString()} tris`, '#facc15'));

            fieldContent.appendChild(table);
        }
        container.appendChild(fieldAcc);
    }

    private renderObstacleDisplay(container: HTMLElement, node: Node): void {
        const vpNode = this.getActiveViewportNode(node);
        const p = { ...vpNode?.parameters, ...node.parameters };

        const { accordion: visAcc, content: visContent } = this.buildAccordion(`obs_vis_${node.id}`, 'CSG Obstacle Representation');
        if (visContent) {
            const table = document.createElement('table');
            table.className = 'property-table';

            const isVisible = node.parameters.visible !== false && !node.parameters.hidden;
            table.appendChild(this.createTableRow('Active in Viewport', this.createCheckbox(isVisible, (val) => {
                this.stateManager.updateNodeParametersInPlace(node.id, { visible: val, hidden: !val });
                this.updateDisplayParam(node, 'show_obstacles', val);
            })));

            const solid = p.obstacles_solid !== false && p.obstaclesSolid !== false;
            table.appendChild(this.createTableRow('Solid Faces', this.createCheckbox(solid, (val) => {
                this.updateDisplayParam(node, 'obstacles_solid', val);
                this.updateDisplayParam(node, 'obstaclesSolid', val);
            })));

            const gridlines = p.obstacles_gridlines !== false && p.obstaclesGridlines !== false;
            table.appendChild(this.createTableRow('Boundary Gridlines', this.createCheckbox(gridlines, (val) => {
                this.updateDisplayParam(node, 'obstacles_gridlines', val);
                this.updateDisplayParam(node, 'obstaclesGridlines', val);
            })));

            const lighting = p.obstacles_lighting !== false && p.obstaclesLighting !== false;
            table.appendChild(this.createTableRow('Direct Surface Lighting', this.createCheckbox(lighting, (val) => {
                this.updateDisplayParam(node, 'obstacles_lighting', val);
                this.updateDisplayParam(node, 'obstaclesLighting', val);
            })));

            const opacity = p.obstacles_opacity !== undefined ? Number(p.obstacles_opacity) : 1.0;
            table.appendChild(this.createTableRow('Obstacle Opacity', this.createSlider(0.0, 1.0, 0.05, opacity, (val) => {
                this.updateDisplayParam(node, 'obstacles_opacity', val);
            })));

            visContent.appendChild(table);
        }
        container.appendChild(visAcc);

        const { accordion: fieldAcc, content: fieldContent } = this.buildAccordion(`obs_field_${node.id}`, 'CFD Pressure Field Sampling');
        if (fieldContent) {
            const table = document.createElement('table');
            table.className = 'property-table';

            const quantities = ['pressure', 'overpressure', 'impulse', 'density', 'velocity', 'temperature', 'afterburn_rate', 'fuel_density'];
            const curQty = p.obstacles_quantity || p.obstaclesQuantity || 'pressure';
            table.appendChild(this.createTableRow('Sampled Field Quantity', this.createDropdown(quantities, curQty, (val) => {
                this.updateDisplayParam(node, 'obstacles_quantity', val);
            })));

            const colormaps = ['rainbow', 'rainbow-blended-white', 'viridis', 'plasma', 'turbo', 'jet', 'coolwarm', 'inferno', 'cividis', 'grayscale'];
            const curCmap = p.obstacles_colormap || p.obstaclesColormap || 'rainbow';
            table.appendChild(this.createTableRow('Colormap Palette', this.createDropdown(colormaps, curCmap, (val) => {
                this.updateDisplayParam(node, 'obstacles_colormap', val);
            })));

            const autoRange = p.obstacles_auto_scale !== false && p.obstaclesAutoScale !== false;
            table.appendChild(this.createTableRow('Auto Dynamic Range', this.createCheckbox(autoRange, (val) => {
                this.updateDisplayParam(node, 'obstacles_auto_scale', val);
            })));

            table.appendChild(this.createTableRow('Min Scalar Value', this.createNumberInput(p.obstacles_min_val !== undefined ? Number(p.obstacles_min_val) : 0, (val) => {
                this.updateDisplayParam(node, 'obstacles_min_val', val);
            })));
            table.appendChild(this.createTableRow('Max Scalar Value', this.createNumberInput(p.obstacles_max_val !== undefined ? Number(p.obstacles_max_val) : 1000000, (val) => {
                this.updateDisplayParam(node, 'obstacles_max_val', val);
            })));

            fieldContent.appendChild(table);
        }
        container.appendChild(fieldAcc);
    }

    private renderChargeDisplay(container: HTMLElement, node: Node): void {
        const vpNode = this.getActiveViewportNode(node);
        const p = { ...vpNode?.parameters, ...node.parameters };
        const activeModel = this.stateManager.getActiveModel();
        const modelHas3D = Boolean(activeModel?.nodes.some(n => n.type === 'CFDSolver3D' || n.type === 'MPMDomain3D' || n.type === 'SPHDomain3D' || n.type === 'FEMDomain3D' || n.type === 'MarineHarbourDomain'));
        const modelHas2D = Boolean(activeModel?.nodes.some(n => n.type === 'CFDSolver2D' || n.type === 'MPMDomain2D'));
        const is1D = node.type === 'Charge1D' || (!modelHas3D && !modelHas2D && Boolean(activeModel?.nodes.some(n => n.type === 'CFDSolver')));
        const is3D = node.type === 'Charge3D' || modelHas3D;

        const { accordion: visAcc, content: visContent } = this.buildAccordion(`charge_vis_${node.id}`, 'Explosive Charge Representation');
        if (visContent) {
            const table = document.createElement('table');
            table.className = 'property-table';

            const isVisible = node.parameters.visible !== false && !node.parameters.hidden;
            table.appendChild(this.createTableRow(is1D ? 'Active in 1D Chart' : 'Active in Viewport', this.createCheckbox(isVisible, (val) => {
                this.stateManager.updateNodeParametersInPlace(node.id, { visible: val, hidden: !val });
            })));

            if (is3D) {
                const solid = p.charge_solid !== false && p.chargeSolid !== false;
                table.appendChild(this.createTableRow('Solid Volume', this.createCheckbox(solid, (val) => {
                    this.updateDisplayParam(node, 'charge_solid', val);
                    this.updateDisplayParam(node, 'chargeSolid', val);
                })));
            }

            if (!is1D) {
                const wireframe = p.charge_wireframe !== false && p.chargeWireframe !== false;
                table.appendChild(this.createTableRow('Wireframe Outline', this.createCheckbox(wireframe, (val) => {
                    this.updateDisplayParam(node, 'charge_wireframe', val);
                    this.updateDisplayParam(node, 'chargeWireframe', val);
                })));
            }

            if (is3D) {
                const lighting = p.charge_lighting !== false && p.chargeLighting !== false;
                table.appendChild(this.createTableRow('Direct Surface Lighting', this.createCheckbox(lighting, (val) => {
                    this.updateDisplayParam(node, 'charge_lighting', val);
                    this.updateDisplayParam(node, 'chargeLighting', val);
                })));
            }

            const opacity = p.charge_opacity !== undefined ? Number(p.charge_opacity) : 0.65;
            table.appendChild(this.createTableRow('Charge Opacity', this.createSlider(0.0, 1.0, 0.05, opacity, (val) => {
                this.updateDisplayParam(node, 'charge_opacity', val);
            })));

            const color = p.charge_color || p.chargeColor || '#ff3d00';
            table.appendChild(this.createTableRow('Color Tint', this.createColorPicker(color, (val) => {
                this.updateDisplayParam(node, 'charge_color', val);
                this.updateDisplayParam(node, 'chargeColor', val);
            })));

            visContent.appendChild(table);
        }
        container.appendChild(visAcc);
    }

    private renderDetonatorDisplay(container: HTMLElement, node: Node): void {
        const vpNode = this.getActiveViewportNode(node);
        const p = { ...vpNode?.parameters, ...node.parameters };
        const activeModel = this.stateManager.getActiveModel();
        const modelHas3D = Boolean(activeModel?.nodes.some(n => n.type === 'CFDSolver3D' || n.type === 'MPMDomain3D' || n.type === 'SPHDomain3D' || n.type === 'FEMDomain3D' || n.type === 'MarineHarbourDomain'));
        const modelHas2D = Boolean(activeModel?.nodes.some(n => n.type === 'CFDSolver2D' || n.type === 'MPMDomain2D'));
        const is1D = !node.type.endsWith('3D') && !modelHas3D && !modelHas2D && Boolean(activeModel?.nodes.some(n => n.type === 'CFDSolver'));
        const is3D = node.type.endsWith('3D') || modelHas3D;

        const { accordion: detAcc, content: detContent } = this.buildAccordion(`det_vis_${node.id}`, 'Detonator Representation');
        if (detContent) {
            const table = document.createElement('table');
            table.className = 'property-table';

            const isVisible = node.parameters.visible !== false && !node.parameters.hidden;
            table.appendChild(this.createTableRow(is1D ? 'Active in 1D Chart' : 'Active in Viewport', this.createCheckbox(isVisible, (val) => {
                this.stateManager.updateNodeParametersInPlace(node.id, { visible: val, hidden: !val });
            })));

            if (is3D) {
                const solid = p.detonators_solid !== false && p.detonator_solid !== false && p.detonatorSolid !== false;
                table.appendChild(this.createTableRow('Solid Sphere Marker', this.createCheckbox(solid, (val) => {
                    this.updateDisplayParam(node, 'detonators_solid', val);
                    this.updateDisplayParam(node, 'detonator_solid', val);
                    this.updateDisplayParam(node, 'detonatorSolid', val);
                })));

                const wireframe = p.detonators_wireframe !== false && p.detonator_wireframe !== false && p.detonatorWireframe !== false;
                table.appendChild(this.createTableRow('Wireframe Outline', this.createCheckbox(wireframe, (val) => {
                    this.updateDisplayParam(node, 'detonators_wireframe', val);
                    this.updateDisplayParam(node, 'detonator_wireframe', val);
                    this.updateDisplayParam(node, 'detonatorWireframe', val);
                })));
            }

            const sz = Number(p.detonators_size ?? p.detonator_size ?? p.detonatorSize ?? 1.0);
            table.appendChild(this.createTableRow('Marker Size Scale', this.createSlider(0.1, 5.0, 0.1, sz, (val) => {
                this.updateDisplayParam(node, 'detonators_size', val);
                this.updateDisplayParam(node, 'detonator_size', val);
                this.updateDisplayParam(node, 'detonatorSize', val);
            })));

            const opacity = Number(p.detonators_opacity ?? p.detonator_opacity ?? p.detonatorOpacity ?? 1.0);
            table.appendChild(this.createTableRow('Marker Opacity', this.createSlider(0.0, 1.0, 0.05, opacity, (val) => {
                this.updateDisplayParam(node, 'detonators_opacity', val);
                this.updateDisplayParam(node, 'detonator_opacity', val);
                this.updateDisplayParam(node, 'detonatorOpacity', val);
            })));

            detContent.appendChild(table);
        }
        container.appendChild(detAcc);
    }

    private renderDomainMeshDisplay(container: HTMLElement, node: Node): void {
        const vpNode = this.getActiveViewportNode(node);
        const p = { ...vpNode?.parameters, ...node.parameters };
        const is3D = isDomainMesh3DNode(node.type);
        const is2D = isDomainMesh2DNode(node.type) || node.parameters?.dimension === '2D';
        const is1D = !is3D && !is2D;

        const { accordion: visAcc, content: visContent } = this.buildAccordion(`mesh_vis_${node.id}`, is1D ? '1D Spatial Grid & Bounds' : 'Computational Grid & Bounds');
        if (visContent) {
            const table = document.createElement('table');
            table.className = 'property-table';

            const isGrid = p.show_grid !== false && p.showGrid !== false;
            table.appendChild(this.createTableRow(is1D ? 'Show 1D Grid Markers' : 'Computational Gridlines', this.createCheckbox(isGrid, (val) => {
                this.updateDisplayParam(node, 'show_grid', val);
                this.updateDisplayParam(node, 'showGrid', val);
            })));

            if (!is1D) {
                const isBox = p.show_grid_box !== false && p.showGridBox !== false;
                table.appendChild(this.createTableRow('Domain Bounding Box', this.createCheckbox(isBox, (val) => {
                    this.updateDisplayParam(node, 'show_grid_box', val);
                    this.updateDisplayParam(node, 'showGridBox', val);
                })));

                const cellEdges = p.grid_meshlines === true || p.cell_edges === true;
                table.appendChild(this.createTableRow('Grid Cell Edges', this.createCheckbox(cellEdges, (val) => {
                    this.updateDisplayParam(node, 'grid_meshlines', val);
                    this.updateDisplayParam(node, 'cell_edges', val);
                })));

                const op = p.grid_opacity !== undefined ? Number(p.grid_opacity) : 1.0;
                table.appendChild(this.createTableRow('Grid Opacity', this.createSlider(0.0, 1.0, 0.05, op, (val) => {
                    this.updateDisplayParam(node, 'grid_opacity', val);
                })));
            }

            const state = this.stateManager.getCurrentState();
            const meshCounts = resolveMeshCounts(node, state ?? undefined);
            table.appendChild(this.createStatRow('Visualized Grid Cells', `${meshCounts.totalCells.toLocaleString()} cells`, '#38bdf8'));

            visContent.appendChild(table);
        }
        container.appendChild(visAcc);

        if (isDomainMesh3DNode(node.type)) {
            this.renderSlicesOverviewSection(container, node);
        }
    }

    private renderVirtualGaugesDisplay(container: HTMLElement, node: Node): void {
        const vpNode = this.getActiveViewportNode(node);
        const p = { ...vpNode?.parameters, ...node.parameters };
        const activeModel = this.stateManager.getActiveModel();
        const modelHas3D = Boolean(activeModel?.nodes.some(n => n.type === 'CFDSolver3D' || n.type === 'MPMDomain3D' || n.type === 'SPHDomain3D' || n.type === 'FEMDomain3D' || n.type === 'MarineHarbourDomain'));
        const modelHas2D = Boolean(activeModel?.nodes.some(n => n.type === 'CFDSolver2D' || n.type === 'MPMDomain2D'));
        const is1D = node.type !== 'VirtualGauges3D' && !modelHas3D && !modelHas2D && Boolean(activeModel?.nodes.some(n => n.type === 'CFDSolver'));
        const is3D = node.type === 'VirtualGauges3D' || modelHas3D;

        const { accordion: visAcc, content: visContent } = this.buildAccordion(`gauge_vis_${node.id}`, 'Virtual Gauges & Overlays');
        if (visContent) {
            const table = document.createElement('table');
            table.className = 'property-table';

            const isVisible = node.parameters.visible !== false && !node.parameters.hidden;
            table.appendChild(this.createTableRow(is1D ? 'Active in 1D Chart' : 'Active in Viewport', this.createCheckbox(isVisible, (val) => {
                this.stateManager.updateNodeParametersInPlace(node.id, { visible: val, hidden: !val });
            })));

            if (is3D) {
                const solid = p.gauge_solid !== false && p.gaugeSolid !== false;
                table.appendChild(this.createTableRow('Solid Sphere Markers', this.createCheckbox(solid, (val) => {
                    this.updateDisplayParam(node, 'gauge_solid', val);
                    this.updateDisplayParam(node, 'gaugeSolid', val);
                })));
            }

            const sz = Number(p.gauge_size ?? p.gaugeSize ?? 1.0);
            table.appendChild(this.createTableRow('Marker Size', this.createSlider(0.1, 5.0, 0.1, sz, (val) => {
                this.updateDisplayParam(node, 'gauge_size', val);
            })));

            const op = Number(p.gauge_opacity ?? p.gaugeOpacity ?? 1.0);
            table.appendChild(this.createTableRow('Marker Opacity', this.createSlider(0.0, 1.0, 0.05, op, (val) => {
                this.updateDisplayParam(node, 'gauge_opacity', val);
            })));

            const quantities = ['pressure', 'overpressure', 'impulse', 'density', 'velocity_magnitude', 'temperature', 'afterburn_rate', 'fuel_density'];
            const curQty = p.gauge_quantity || p.gaugeQuantity || 'pressure';
            table.appendChild(this.createTableRow('Monitored Quantity', this.createDropdown(quantities, curQty, (val) => {
                this.updateDisplayParam(node, 'gauge_quantity', val);
            })));

            visContent.appendChild(table);
        }
        container.appendChild(visAcc);
    }

    private renderGenericDisplay(container: HTMLElement, node: Node): void {
        const { accordion: visAcc, content: visContent } = this.buildAccordion(`generic_vis_${node.id}`, 'Viewport Representation & Visuals');
        if (visContent) {
            const table = document.createElement('table');
            table.className = 'property-table';

            const isVisible = node.parameters.visible !== false && !node.parameters.hidden;
            table.appendChild(this.createTableRow('Visibility', this.createCheckbox(isVisible, (val) => {
                this.updateDisplayParam(node, 'visible', val);
                this.updateDisplayParam(node, 'hidden', !val);
            })));

            const repModes = ['Surface', 'Surface With Edges', 'Wireframe', 'Points', 'Volume Rendering', 'Particle Spheres'];
            const currentRep = node.parameters.representation_mode || 'Surface';
            table.appendChild(this.createTableRow('Representation', this.createDropdown(repModes, currentRep, (val) => {
                this.updateDisplayParam(node, 'representation_mode', val);
            })));

            const currentOpacity = node.parameters.opacity !== undefined ? Number(node.parameters.opacity) : 1.0;
            table.appendChild(this.createTableRow('Opacity', this.createSlider(0.0, 1.0, 0.05, currentOpacity, (val) => {
                this.updateDisplayParam(node, 'opacity', val);
            })));

            const colormaps = ['rainbow', 'rainbow-blended-white', 'viridis', 'plasma', 'turbo', 'jet', 'coolwarm', 'inferno', 'cividis', 'grayscale'];
            const currentCmap = node.parameters.colormap || 'rainbow';
            table.appendChild(this.createTableRow('Colormap', this.createDropdown(colormaps, currentCmap, (val) => {
                this.updateDisplayParam(node, 'colormap', val);
            })));

            const autoRange = node.parameters.auto_range !== false;
            table.appendChild(this.createTableRow('Auto Scalar Range', this.createCheckbox(autoRange, (val) => {
                this.updateDisplayParam(node, 'auto_range', val);
            })));

            visContent.appendChild(table);
        }
        container.appendChild(visAcc);
    }

    private createStatRow(label: string, valueText: string, highlightColor: string = '#38bdf8'): HTMLTableRowElement {
        const row = document.createElement('tr');
        row.className = 'property-row property-stat-row';
        const labelCell = document.createElement('td');
        labelCell.className = 'property-label-cell';
        labelCell.innerHTML = `<span class="property-label-text" style="color: #94a3b8; font-weight: 500;">${label}</span>`;

        const valCell = document.createElement('td');
        valCell.className = 'property-value-cell';
        valCell.innerHTML = `<span style="font-family: 'JetBrains Mono', monospace; font-size: 10px; color: ${highlightColor}; font-weight: 600;">${valueText}</span>`;

        row.appendChild(labelCell);
        row.appendChild(valCell);
        return row;
    }

    private createAccordion(
        groupId: string,
        title: string,
        params: { key: string; value: any; label?: string }[],
        node: Node
    ): HTMLElement {
        const accordion = document.createElement('div');
        const isCollapsed = this.collapsedAccordions.has(groupId);
        accordion.className = `property-accordion ${isCollapsed ? 'collapsed' : 'open'}`;

        const header = document.createElement('div');
        header.className = 'accordion-header';
        header.innerHTML = `
            <span class="accordion-caret">${isCollapsed ? '▶' : '▼'}</span>
            <span class="accordion-title">${title}</span>
            <span class="accordion-count">(${params.length})</span>
        `;
        header.addEventListener('click', () => {
            if (this.collapsedAccordions.has(groupId)) {
                this.collapsedAccordions.delete(groupId);
            } else {
                this.collapsedAccordions.add(groupId);
            }
            this.render(true);
        });

        accordion.appendChild(header);

        if (!isCollapsed) {
            const content = document.createElement('div');
            content.className = 'accordion-content';

            const table = document.createElement('table');
            table.className = 'property-table';

            const state = this.stateManager.getCurrentState();

            // Inject contextual discretization metrics at the top of specific parameter groups
            if (groupId === 'mesh_geom') {
                const meshCounts = resolveMeshCounts(node, state ?? undefined);
                if (meshCounts.dimension === '1D') {
                    const r = this.createStatRow('Calculated 1D Cells', `${meshCounts.n_cells.toLocaleString()} cells`, '#38bdf8');
                    r.dataset.meshStat = 'total';
                    table.appendChild(r);
                } else if (meshCounts.dimension === '2D') {
                    const g = this.createStatRow('Calculated 2D Grid', `${meshCounts.nr} × ${meshCounts.nz} cells`, '#38bdf8');
                    g.dataset.meshStat = 'grid';
                    table.appendChild(g);
                    const t = this.createStatRow('Total Grid Cells', `${meshCounts.totalCells.toLocaleString()} cells`, '#38bdf8');
                    t.dataset.meshStat = 'total';
                    table.appendChild(t);
                } else if (meshCounts.dimension === '3D') {
                    const femDomain = state?.nodes.find(n => n.type === 'FEMDomain3D');
                    const mpmDomain = state?.nodes.find(n => isParticleDomain3DNode(n.type));
                    const isFEMVoxel = Boolean(femDomain && !state?.nodes.some(n => n.type === 'CFDSolver3D') && !mpmDomain);
                    const g = this.createStatRow(isFEMVoxel ? 'Voxel Lattice Grid' : 'Calculated 3D Grid', `${meshCounts.nx} × ${meshCounts.ny} × ${meshCounts.nz} cells`, '#38bdf8');
                    g.dataset.meshStat = 'grid';
                    table.appendChild(g);
                    const t = this.createStatRow(isFEMVoxel ? 'Total Lattice Voxels' : 'Total Grid Cells', `${meshCounts.totalCells.toLocaleString()} cells`, '#38bdf8');
                    t.dataset.meshStat = 'total';
                    table.appendChild(t);
                    if (isFEMVoxel && femDomain) {
                        const fCounts = resolveFEMCounts(femDomain, state ?? undefined);
                        const topoLbl = (fCounts.elementTopology === 'Tet4_ANP' || fCounts.elementTopology === 'Tet4') ? 'Tet4' : 'Hex8';
                        const fRow = this.createStatRow('Discretized FEM Elements', `${fCounts.totalElements.toLocaleString()} ${topoLbl} elements (${fCounts.objCount} bodies)`, '#4ade80');
                        fRow.dataset.meshStat = 'fem_elements';
                        table.appendChild(fRow);
                    } else if (mpmDomain) {
                        const mCounts = resolveMPMCounts(mpmDomain, state ?? undefined);
                        const live = mCounts.liveStats;
                        const pts = (live && live.activeParticles > 0) ? live.activeParticles : (mCounts.connectedParticles ?? 0);
                        const liveTag = (live && live.activeParticles > 0) ? ' LIVE' : '';
                        const particleKind = mpmDomain.type === 'SPHDomain3D' ? 'γ-SPH' : 'MPM';
                        const pRow = this.createStatRow(`Discretized ${particleKind} Particles`, `${pts.toLocaleString()} particles${liveTag} (${mCounts.objCount} bodies)`, '#c084fc');
                        pRow.dataset.meshStat = 'mpm_particles';
                        table.appendChild(pRow);
                    }
                    const b = this.createStatRow('Domain Bounds Box', `${(meshCounts.dim_x ?? 1).toFixed(3)} × ${(meshCounts.dim_y ?? 1).toFixed(3)} × ${(meshCounts.dim_z ?? 1).toFixed(3)} m`, '#cbd5e1');
                    b.dataset.meshStat = 'bounds';
                    table.appendChild(b);
                    const v = this.createStatRow('Domain Volume', `${(meshCounts.volume ?? 0).toFixed(4)} m³`, '#cbd5e1');
                    v.dataset.meshStat = 'volume';
                    table.appendChild(v);
                }
            } else if (groupId === 'cfd_numerics') {
                const meshCounts = resolveMeshCounts(node, state ?? undefined);
                if (meshCounts.totalCells > 0) {
                    const r = this.createStatRow('Eulerian Background Grid', `${meshCounts.totalCells.toLocaleString()} cells (${meshCounts.dimension})`, '#38bdf8');
                    r.dataset.meshStat = 'cfd_cells';
                    table.appendChild(r);
                }
            } else if (groupId === 'mpm_seeding' || groupId === 'mpm_geom') {
                if (groupId === 'mpm_seeding') {
                    const mpmCounts = resolveMPMCounts(node, state ?? undefined);
                    const pRow = this.createStatRow('Discretized Particles', `${mpmCounts.estParticles?.toLocaleString()} particles (PPC = ${mpmCounts.ppc})`, '#c084fc');
                    pRow.dataset.mpmStat = 'particles';
                    table.appendChild(pRow);
                    const sRow = this.createStatRow('Particle Grid Spacing', `${((mpmCounts.p_dx ?? 0.01) * 1000).toFixed(2)} mm`, '#4ec9b0');
                    sRow.dataset.mpmStat = 'spacing';
                    table.appendChild(sRow);
                    const mRow = this.createStatRow('Particle Memory', `RAM ${(mpmCounts.ramMB ?? 0).toFixed(2)} MB · VRAM ${(mpmCounts.vramMB ?? 0).toFixed(2)} MB`, '#38bdf8');
                    mRow.dataset.mpmStat = 'memory';
                    table.appendChild(mRow);
                    if (mpmCounts.shapeType === 'STL' && mpmCounts.stlMeta) {
                        table.appendChild(this.createStatRow('STL Triangle Count', `${mpmCounts.stlMeta.triangleCount.toLocaleString()} tris`, '#facc15'));
                    }
                }
            } else if (groupId === 'mpm_numerics') {
                const mpmCounts = resolveMPMCounts(node, state ?? undefined);
                const live = mpmCounts.liveStats;
                const fmtMB = (mb: number) => mb >= 1024 ? `${(mb / 1024).toFixed(2)} GB` : `${mb.toFixed(1)} MB`;
                const dispPts = (live && live.activeParticles > 0) ? live.activeParticles : (mpmCounts.connectedParticles ?? 0);
                const ptsSuffix = (live && live.activeParticles > 0) ? ' particles (LIVE)' : ' particles (est.)';
                const bodyKind = node.type === 'SPHDomain3D' ? 'γ-SPH' : 'MPM';
                const bRow = this.createStatRow(`Connected ${bodyKind} Bodies`, `${mpmCounts.objCount} objects`, '#c084fc');
                bRow.dataset.mpmDomainStat = 'bodies';
                table.appendChild(bRow);
                const pRow = this.createStatRow('Total Active Particles', `${dispPts.toLocaleString()}${ptsSuffix}`, '#c084fc');
                pRow.dataset.mpmDomainStat = 'particles';
                table.appendChild(pRow);
                const soaMb = (live && live.vramSoAMB > 0) ? live.vramSoAMB : (mpmCounts.totalVramMB ?? 0);
                const vRow = this.createStatRow('Particle SoA VRAM', `${fmtMB(soaMb)} (${mpmCounts.bytesPerParticle ?? 116} B/p)`, '#38bdf8');
                vRow.dataset.mpmDomainStat = 'vram';
                table.appendChild(vRow);
                const gridText = (live && live.vramTotalMB > 0)
                    ? `${fmtMB(live.vramTotalMB)} total (Grid ${fmtMB(live.vramGridMB)}${live.vramDfgsMB > 0 ? ` · DFGS ${fmtMB(live.vramDfgsMB)}` : ''})`
                    : `${fmtMB(mpmCounts.estTotalVramMB ?? soaMb)} total (Grid ${fmtMB(mpmCounts.estGridVramMB ?? 0)}${(mpmCounts.estDfgsVramMB ?? 0) > 0 ? ` · DFGS ${fmtMB(mpmCounts.estDfgsVramMB ?? 0)}` : ''})`;
                const gRow = this.createStatRow('Est. Total Solver VRAM', gridText, '#38bdf8');
                gRow.dataset.mpmDomainStat = 'grid_vram';
                table.appendChild(gRow);
            } else if (groupId === 'fem_geom') {
                const femCounts = resolveFEMCounts(node, state ?? undefined);
                const topoLbl = (femCounts.elementTopology === 'Tet4_ANP' || femCounts.elementTopology === 'Tet4') ? 'Tet4' : 'Hex8';
                const eRow = this.createStatRow('Discretized Elements', `${femCounts.numElements.toLocaleString()} ${topoLbl} elements${femCounts.isVoxelized ? ' (Voxel)' : ''}`, '#4ade80');
                eRow.dataset.femStat = 'elements';
                table.appendChild(eRow);
                const nRow = this.createStatRow('Structural Nodal Points', `${femCounts.numNodes.toLocaleString()} nodes`, '#4ade80');
                nRow.dataset.femStat = 'nodes';
                table.appendChild(nRow);
                const dRow = this.createStatRow('Element Spacing / Dimensions', `${((femCounts.dx ?? 0.01) * 1000).toFixed(2)} × ${((femCounts.dy ?? 0.01) * 1000).toFixed(2)} × ${((femCounts.dz ?? 0.01) * 1000).toFixed(2)} mm`, '#38bdf8');
                dRow.dataset.femStat = 'spacing';
                table.appendChild(dRow);
                const volRow = this.createStatRow('Discretized Body Volume', `${(femCounts.volume ?? 0).toFixed(6)} m³`, '#cbd5e1');
                volRow.dataset.femStat = 'volume';
                table.appendChild(volRow);
                const mRow = this.createStatRow('Est. FEM VRAM Footprint', `${(femCounts.vramMB ?? 0).toFixed(2)} MB`, '#38bdf8');
                mRow.dataset.femStat = 'vram';
                table.appendChild(mRow);
            } else if (groupId === 'fem_numerics' || groupId === 'fem_damage' || groupId === 'fem_global_disc') {
                const femCounts = resolveFEMCounts(node, state ?? undefined);
                const topoLbl = (femCounts.elementTopology === 'Tet4_ANP' || femCounts.elementTopology === 'Tet4') ? 'Tet4' : 'Hex8';
                if (groupId === 'fem_numerics' || groupId === 'fem_global_disc') {
                    const bRow = this.createStatRow('Connected Structural Bodies', `${femCounts.objCount} bodies`, '#4ade80');
                    bRow.dataset.femDomainStat = 'bodies';
                    table.appendChild(bRow);
                    const eRow = this.createStatRow('Total Finite Elements', `${femCounts.totalElements.toLocaleString()} ${topoLbl} elements`, '#4ade80');
                    eRow.dataset.femDomainStat = 'elements';
                    table.appendChild(eRow);
                    const nRow = this.createStatRow('Estimated Total Nodes', `~${femCounts.totalNodes.toLocaleString()} nodes`, '#4ade80');
                    nRow.dataset.femDomainStat = 'nodes';
                    table.appendChild(nRow);
                    const vRow = this.createStatRow('Est. Total FEM VRAM', `${(femCounts.totalVramMB ?? 0).toFixed(2)} MB`, '#38bdf8');
                    vRow.dataset.femDomainStat = 'vram';
                    table.appendChild(vRow);
                } else if (groupId === 'fem_damage' && femCounts.convertToMpm) {
                    const dRow = this.createStatRow('Potential Debris Particles', `${femCounts.maxDebrisParticles.toLocaleString()} particles (${femCounts.mpmParticlesPerElem} pts/elem)`, '#eab308');
                    dRow.dataset.femDomainStat = 'debris';
                    table.appendChild(dRow);
                }
            } else if (groupId === 'dyna_import') {
                const femCounts = resolveFEMCounts(node, state ?? undefined);
                table.appendChild(this.createStatRow('Keyword Mesh Elements', `${femCounts.totalElements.toLocaleString()} elements`, '#4ade80'));
                if (femCounts.numSolids !== undefined && femCounts.numBeams !== undefined && (femCounts.numSolids > 0 || femCounts.numBeams > 0)) {
                    table.appendChild(this.createStatRow('Solid Elements', `${femCounts.numSolids.toLocaleString()} solids`, '#4ade80'));
                    table.appendChild(this.createStatRow('Rebar / Beam Elements', `${femCounts.numBeams.toLocaleString()} beams`, '#38bdf8'));
                }
                table.appendChild(this.createStatRow('Keyword Nodal Points', `${femCounts.totalNodes.toLocaleString()} nodes`, '#4ade80'));
                if (femCounts.bounds) {
                    const bx = (femCounts.bounds[1] - femCounts.bounds[0]).toFixed(2);
                    const by = (femCounts.bounds[3] - femCounts.bounds[2]).toFixed(2);
                    const bz = (femCounts.bounds[5] - femCounts.bounds[4]).toFixed(2);
                    table.appendChild(this.createStatRow('Bounding Box', `${bx} × ${by} × ${bz} m`, '#cbd5e1'));
                }
                table.appendChild(this.createStatRow('Est. FEM VRAM Footprint', `${(femCounts.totalVramMB ?? 0).toFixed(2)} MB`, '#38bdf8'));
            } else if (groupId === 'stl_import') {
                const geomCounts = resolveGeometryCounts(node, state ?? undefined);
                table.appendChild(this.createStatRow('Surface Triangles', `${(geomCounts.triangleCount ?? 0).toLocaleString()} tris`, '#facc15'));
                table.appendChild(this.createStatRow('Watertight Volume', `${((geomCounts.volume ?? 0.001) * 1e6).toFixed(2)} cm³`, '#facc15'));
            } else if (groupId === 'primitive_geom') {
                const geomCounts = resolveGeometryCounts(node, state ?? undefined);
                const wedgesPart = (geomCounts.wedges ?? 0) > 0 ? ` · ${geomCounts.wedges} Wedges` : '';
                table.appendChild(this.createStatRow('Total Primitives', `${geomCounts.count} shapes`, '#facc15'));
                table.appendChild(this.createStatRow('Shapes Breakdown', `${geomCounts.boxes ?? 0} Boxes · ${geomCounts.spheres ?? 0} Spheres · ${geomCounts.cylinders ?? 0} Cylinders${wedgesPart}`, '#cbd5e1'));
            } else if (groupId === 'fsi_numerics' || groupId === 'fsi_structure') {
                const cCounts = resolveCouplerCounts(node, state ?? undefined);
                table.appendChild(this.createStatRow('Coupled Fluid Grid', `${cCounts.fluidCells.toLocaleString()} Eulerian cells`, '#38bdf8'));
                if (node.type === 'FEMFSICoupler3D') {
                    table.appendChild(this.createStatRow('Coupled Solid Structure', `${cCounts.solidElements.toLocaleString()} FEM elements`, '#4ade80'));
                } else {
                    table.appendChild(this.createStatRow('Coupled Solid Structure', `${cCounts.solidParticles.toLocaleString()} MPM particles`, '#c084fc'));
                }
            } else if (groupId === 'gauges_config') {
                const tCounts = resolveTelemetryCounts(node, state ?? undefined);
                table.appendChild(this.createStatRow('Active Sensor Probes', `${tCounts.gaugeCount ?? 0} probe points`, '#fb923c'));
                table.appendChild(this.createStatRow('Monitored Quantities', `${tCounts.activeFieldsCount ?? 0} physical fields`, '#fb923c'));
            } else if (groupId === 'vtk_domains') {
                const tCounts = resolveTelemetryCounts(node, state ?? undefined);
                table.appendChild(this.createStatRow('Active Export Domains', `${(tCounts.exportDomains ?? []).join(', ') || 'None'}`, '#fb923c'));
            } else if (groupId === 'vp_mpm') {
                const mpmDom = state?.nodes.find(n => isParticleDomain3DNode(n.type) || n.type === 'MPMDomain2D');
                let totalMpm = 0;
                let liveTag = '';
                if (mpmDom) {
                    const mc = resolveMPMCounts(mpmDom, state ?? undefined);
                    const live = mc.liveStats;
                    totalMpm = (live && live.activeParticles > 0) ? live.activeParticles : (mc.connectedParticles ?? 0);
                    liveTag = (live && live.activeParticles > 0) ? ' LIVE' : '';
                } else {
                    state?.nodes.filter(n => isParticleObject3DNode(n.type) || n.type === 'MPMObject2D').forEach(n => {
                        const m = resolveMPMCounts(n, state);
                        totalMpm += m.estParticles ?? 0;
                    });
                }
                const particleKind = isModelSphContext(state?.nodes) ? 'γ-SPH' : 'MPM';
                const pRow = this.createStatRow(`Discretized ${particleKind} Particles`, `${totalMpm.toLocaleString()} particles${liveTag}`, '#c084fc');
                pRow.dataset.vpStat = 'mpm_particles';
                table.appendChild(pRow);
            } else if (groupId === 'vp_fem') {
                let totalFem = 0;
                const femDomains = state?.nodes.filter(n => n.type === 'FEMDomain3D') || [];
                const femSources = femDomains.length > 0
                    ? femDomains
                    : (state?.nodes.filter(n => n.type === 'FEMObject3D' || n.type === 'LSDynaImporter3D' || n.type === 'FEMBeam3D' || n.type === 'FEMRebar3D') || []);
                let topoLbl = 'Hex8';
                femSources.forEach(n => {
                    const f = resolveFEMCounts(n, state ?? undefined);
                    totalFem += (f.totalElements || f.numElements);
                    if (f.elementTopology === 'Tet4_ANP' || f.elementTopology === 'Tet4') topoLbl = 'Tet4';
                });
                const eRow = this.createStatRow('Structural FEM Elements', `${totalFem.toLocaleString()} ${topoLbl} elements`, '#4ade80');
                eRow.dataset.vpStat = 'fem_elements';
                table.appendChild(eRow);
            }

            const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
            const isHarbourModel = isDomainMesh3DNode(node.type) && owningModel?.nodes.some((n: any) => n.type === 'MarineHarbourDomain' || n.parameters?.init_mode === 'Hydrostatic_Stratified_3D');
            const matDiffMap = new Map<string, MaterialPresetDiffItem>();
            if (node.type === 'Material') {
                const diff = getMaterialPresetDiff(node.parameters);
                if (diff.basePreset) {
                    diff.modifiedParams.forEach(m => matDiffMap.set(m.key, m));
                }
            }

            for (const param of params) {
                let displayValue = param.value;
                if (node.type === 'FEMDomain3D' && param.key === 'voxel_size' && state) {
                    const linkedMesh = resolveLinkedFEMVoxelMesh(state, node);
                    const gridCs = Number(linkedMesh?.parameters?.cell_size ?? 0);
                    if (linkedMesh && gridCs > 0) {
                        displayValue = gridCs;
                    }
                }
                const widget = this.createWidgetForParam(node, param.key, displayValue);
                const info = getParameterInfo(param.key, node.type, isModelSphContext(state?.nodes));
                let labelText = info?.label || param.label || this.formatKeyToLabel(param.key);
                if (isHarbourModel) {
                    if (param.key === 'bc_z_min') labelText = 'Z-Min Face Boundary [Deep Bedrock Base]';
                    else if (param.key === 'bc_z_max') labelText = 'Z-Max Face Boundary [Atmospheric Sky]';
                }
                
                const row = this.createTableRow(labelText, widget, param.key, node.type, info?.unit);
                if (node.type === 'Material') {
                    this.applyRowModifiedState(row, matDiffMap.get(param.key), node);
                } else if (node.type === 'FEMObject3D' && param.key === 'voxel_size') {
                    const valueCell = row.querySelector('.property-value-cell');
                    if (valueCell) {
                        const rawV = Number(param.value ?? 0);
                        const { voxelH } = resolveFEMObjectVoxelAndTopology(node, state ?? undefined);
                        const hint = document.createElement('div');
                        hint.dataset.femObjStat = 'voxel_inherit';
                        hint.style.cssText = 'font-size: 10px; margin-top: 2px; font-family: "JetBrains Mono", monospace;';
                        if (!(rawV > 1e-9)) {
                            if (voxelH > 1e-9) {
                                const mmStr = `${Number((voxelH * 1000).toPrecision(4))} mm`;
                                hint.style.color = '#38bdf8';
                                hint.textContent = `0 = Inherit (${voxelH} m / ${mmStr} from FEM Voxel Grid)`;
                            } else {
                                hint.style.color = '#94a3b8';
                                hint.textContent = '0 = Structured nx×ny×nz (no Voxel Grid)';
                            }
                        } else {
                            const mmStr = `${Number((rawV * 1000).toPrecision(4))} mm`;
                            hint.style.color = '#4ade80';
                            hint.textContent = `Per-body override (${mmStr}) · set 0 to inherit`;
                        }
                        valueCell.appendChild(hint);
                    }
                } else if (node.type === 'FEMDomain3D' && param.key === 'voxel_size' && state) {
                    const linkedMesh = resolveLinkedFEMVoxelMesh(state, node);
                    const valueCell = row.querySelector('.property-value-cell');
                    if (linkedMesh && valueCell) {
                        const hint = document.createElement('div');
                        hint.style.cssText = 'font-size: 10px; margin-top: 2px; color: #38bdf8; font-family: "JetBrains Mono", monospace;';
                        const gridName = linkedMesh.parameters?.name || linkedMesh.id;
                        hint.textContent = `Synced 1:1 with ${gridName} cell_size`;
                        valueCell.appendChild(hint);
                    }
                }
                table.appendChild(row);
            }

            content.appendChild(table);
            accordion.appendChild(content);
        }

        return accordion;
    }

    private formatStandardPresetVal(val: any): string {
        if (typeof val === 'boolean') return val ? 'Enabled' : 'Disabled';
        const n = Number(val);
        if (val !== '' && val !== null && !isNaN(n)) {
            if (n === 0) return '0';
            const abs = Math.abs(n);
            if (abs >= 1e5 || abs < 1e-3) return n.toExponential(3);
            return Number(n.toPrecision(5)).toString();
        }
        return String(val ?? '');
    }

    private applyRowModifiedState(row: HTMLTableRowElement, modItem: MaterialPresetDiffItem | undefined, node: Node): void {
        const labelCell = row.querySelector('.property-label-cell');
        const valueCell = row.querySelector('.property-value-cell');
        if (!labelCell || !valueCell) return;

        const isCurrentlyModified = row.classList.contains('property-row-modified');
        if (!modItem && !isCurrentlyModified) return;

        const activeEl = document.activeElement as HTMLElement | null;
        const hadFocus = Boolean(activeEl && valueCell.contains(activeEl));

        // Clean previous modified markers
        row.classList.remove('property-row-modified');
        labelCell.querySelector('.property-modified-badge')?.remove();
        valueCell.querySelector('.property-revert-btn')?.remove();
        const existingWrap = valueCell.querySelector('.property-value-mod-wrap');
        if (existingWrap) {
            const child = existingWrap.firstElementChild;
            if (child) valueCell.appendChild(child);
            existingWrap.remove();
        }

        if (!modItem) {
            if (hadFocus && activeEl) activeEl.focus();
            return;
        }

        row.classList.add('property-row-modified');
        const baseName = node.parameters['base_preset'] || 'Preset';
        const stdStr = this.formatStandardPresetVal(modItem.standardVal);

        const badge = document.createElement('span');
        badge.className = 'property-modified-badge';
        badge.textContent = 'NON-STD';
        badge.title = `Modified from ${baseName} standard: ${stdStr}`;
        labelCell.appendChild(badge);

        const existingWidget = valueCell.firstElementChild as HTMLElement | null;
        if (existingWidget) {
            const wrap = document.createElement('div');
            wrap.className = 'property-value-mod-wrap';
            wrap.style.display = 'flex';
            wrap.style.alignItems = 'center';
            wrap.style.gap = '4px';
            wrap.style.width = '100%';
            existingWidget.style.flex = '1';
            existingWidget.style.minWidth = '0';
            wrap.appendChild(existingWidget);

            const revertBtn = document.createElement('button');
            revertBtn.type = 'button';
            revertBtn.className = 'property-revert-btn';
            revertBtn.textContent = '↺';
            revertBtn.title = `Revert to ${baseName} standard (${stdStr})`;
            revertBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                e.preventDefault();
                this.updateNodeParam(node, modItem.key, modItem.standardVal);
                this.render(true);
            });
            wrap.appendChild(revertBtn);
            valueCell.appendChild(wrap);
            if (hadFocus && activeEl) activeEl.focus();
        }
    }

    private createTableRow(
        label: string,
        widget: HTMLElement,
        paramKey?: string,
        nodeType?: NodeType,
        unit?: string
    ): HTMLTableRowElement {
        const row = document.createElement('tr');
        row.className = 'property-row';
        if (paramKey) {
            row.dataset.paramKey = paramKey;
            if (widget) {
                if (widget.matches('input, select, textarea')) {
                    (widget as HTMLElement).dataset.paramKey = paramKey;
                } else {
                    const innerInput = widget.querySelector('input, select, textarea') as HTMLElement | null;
                    if (innerInput && !innerInput.dataset.paramKey) {
                        innerInput.dataset.paramKey = paramKey;
                    }
                }
            }
        }

        const labelCell = document.createElement('td');
        labelCell.className = 'property-label-cell';

        const labelSpan = document.createElement('span');
        labelSpan.className = 'property-label-text';
        labelSpan.textContent = label;

        labelCell.appendChild(labelSpan);

        if (unit) {
            const unitSpan = document.createElement('span');
            unitSpan.className = 'property-unit-badge';
            unitSpan.textContent = `[${unit}]`;
            labelCell.appendChild(unitSpan);
        }

        if (paramKey && nodeType) {
            const popoverBtn = document.createElement('button');
            popoverBtn.className = 'property-info-icon';
            popoverBtn.textContent = '?';
            popoverBtn.title = 'Parameter definition & physics help';
            popoverBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                showParameterPopover(popoverBtn, paramKey, nodeType, e, isModelSphContext(this.stateManager.getActiveModel()?.nodes));
            });
            labelCell.appendChild(popoverBtn);
        }
        const valueCell = document.createElement('td');
        valueCell.className = 'property-value-cell';
        valueCell.appendChild(widget);

        row.appendChild(labelCell);
        row.appendChild(valueCell);
        return row;
    }

    private createWidgetForParam(node: Node, key: string, value: any): HTMLElement {
        if (key === 'material') {
            const state = this.stateManager.getCurrentState();
            const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
            const candidateNodes = owningModel ? owningModel.nodes : (state ? state.nodes : []);
            const matNodes = getCompatibleMaterialsForNode(node, candidateNodes);
            const select = document.createElement('select');
            select.className = 'property-select';
            select.id = `param-input-${node.id}-${key}`;

            const defOption = document.createElement('option');
            defOption.value = '';
            defOption.textContent = '(None / Disconnected)';
            select.appendChild(defOption);

            // Determine currently connected material node id
            let currentMatId = node.parameters['material'] || '';
            if (!currentMatId && state) {
                const conn = state.connections.find(c => (c.toNode === node.id && c.toPort === 'material') || (c.fromNode === node.id && c.fromPort === 'material'));
                if (conn) {
                    currentMatId = conn.toNode === node.id ? conn.fromNode : conn.toNode;
                }
            }

            let found = false;
            matNodes.forEach(mat => {
                const opt = document.createElement('option');
                opt.value = mat.id;
                const matSummary = mat.parameters.preset || mat.parameters.composition || mat.parameters.material_type || mat.parameters.material_model || 'Material';
                opt.textContent = `${(mat as any).name || mat.parameters?.name || mat.type} [${mat.id.substring(0, 8)}] (${matSummary})`;
                if (mat.id === currentMatId) {
                    opt.selected = true;
                    found = true;
                }
                select.appendChild(opt);
            });

            if (!found && currentMatId) {
                const opt = document.createElement('option');
                opt.value = currentMatId;
                opt.textContent = `External Material [${currentMatId.substring(0, 8)}]`;
                opt.selected = true;
                select.appendChild(opt);
            }

            select.addEventListener('change', () => {
                const newMatId = select.value;
                this.updateNodeParam(node, 'material', newMatId);
                this.syncMaterialConnection(node.id, newMatId);
            });

            return select;
        }

        if (key === 'seawater_material' || key === 'water_material') {
            const state = this.stateManager.getCurrentState();
            const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
            const candidateNodes = owningModel ? owningModel.nodes : (state ? state.nodes : []);
            const matNodes = candidateNodes.filter(n => n.type === 'Material');
            const select = document.createElement('select');
            select.className = 'property-select';
            select.id = `param-input-${node.id}-${key}`;

            const defOption = document.createElement('option');
            defOption.value = '';
            defOption.textContent = '(None / Disconnected)';
            select.appendChild(defOption);

            let currentWaterId = node.parameters['seawater_material'] || node.parameters['water_material'] || '';
            if (!currentWaterId && state) {
                const conn = state.connections.find(c => 
                    (c.toNode === node.id && (c.toPort === 'water' || c.toPort === 'seawater')) ||
                    (c.fromNode === node.id && (c.fromPort === 'water' || c.fromPort === 'seawater'))
                );
                if (conn) {
                    currentWaterId = conn.toNode === node.id ? conn.fromNode : conn.toNode;
                }
            }

            let found = false;
            matNodes.forEach(mat => {
                const opt = document.createElement('option');
                opt.value = mat.id;
                const matSummary = formatMaterialSummary(mat);
                opt.textContent = `${(mat as any).name || mat.parameters?.name || mat.type} [${mat.id.substring(0, 8)}] (${matSummary})`;
                if (mat.id === currentWaterId) {
                    opt.selected = true;
                    found = true;
                }
                select.appendChild(opt);
            });

            if (!found && currentWaterId) {
                const opt = document.createElement('option');
                opt.value = currentWaterId;
                opt.textContent = `External Material [${currentWaterId.substring(0, 8)}]`;
                opt.selected = true;
                select.appendChild(opt);
            }

            select.addEventListener('change', () => {
                const newWaterId = select.value;
                this.updateNodeParam(node, 'seawater_material', newWaterId);
                this.updateNodeParam(node, 'water_material', newWaterId);
                this.syncWaterConnection(node.id, newWaterId);
            });

            return select;
        }

        if (key === 'seabed_foundation') {
            const state = this.stateManager.getCurrentState();
            const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
            const candidateNodes = owningModel ? owningModel.nodes : (state ? state.nodes : []);
            const matNodes = candidateNodes.filter(n => n.type === 'Material');
            const select = document.createElement('select');
            select.className = 'property-select';
            select.id = `param-input-${node.id}-${key}`;

            const defOption = document.createElement('option');
            defOption.value = '';
            defOption.textContent = '(None / Disconnected)';
            select.appendChild(defOption);

            let currentSeabedId = node.parameters['seabed_foundation'] || '';
            if (!currentSeabedId && state) {
                const conn = state.connections.find(c => 
                    (c.toNode === node.id && c.toPort === 'seabed') ||
                    (c.fromNode === node.id && c.fromPort === 'seabed')
                );
                if (conn) {
                    currentSeabedId = conn.toNode === node.id ? conn.fromNode : conn.toNode;
                }
            }

            let found = false;
            matNodes.forEach(mat => {
                const opt = document.createElement('option');
                opt.value = mat.id;
                const matSummary = formatMaterialSummary(mat);
                opt.textContent = `${(mat as any).name || mat.parameters?.name || mat.type} [${mat.id.substring(0, 8)}] (${matSummary})`;
                if (mat.id === currentSeabedId) {
                    opt.selected = true;
                    found = true;
                }
                select.appendChild(opt);
            });

            if (!found && currentSeabedId) {
                const opt = document.createElement('option');
                opt.value = currentSeabedId;
                opt.textContent = `External Material [${currentSeabedId.substring(0, 8)}]`;
                opt.selected = true;
                select.appendChild(opt);
            }

            select.addEventListener('change', () => {
                const newSeabedId = select.value;
                this.updateNodeParam(node, 'seabed_foundation', newSeabedId);
                this.syncSeabedConnection(node.id, newSeabedId);
            });

            return select;
        }

        if (key === 'connected_detonators' && ['MPMDomain3D', 'SPHDomain3D', 'CFDSolver3D', 'MPMDomain2D', 'CFDSolver2D', 'MarineHarbourDomain', 'FEMDomain3D'].includes(node.type)) {
            const select = document.createElement('select');
            select.className = 'property-select';
            select.id = `param-input-${node.id}-${key}`;

            const defOption = document.createElement('option');
            defOption.value = '';
            defOption.textContent = '(None / Disconnected)';
            select.appendChild(defOption);

            const state = this.stateManager.getCurrentState();
            const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
            const candidateNodes = owningModel ? owningModel.nodes : (state ? state.nodes : []);
            const is3D = node.type === 'MPMDomain3D' || node.type === 'SPHDomain3D' || node.type === 'CFDSolver3D' || node.type === 'MarineHarbourDomain' || node.type === 'FEMDomain3D';
            const detNodes = candidateNodes.filter(n => is3D 
                ? (n.type === 'DetonatorLocation3D' || n.type === 'TriggerLocation3D') 
                : (n.type === 'DetonatorLocation' || n.type === 'TriggerLocation'));

            let currentDetId = node.parameters['connected_detonators'] || '';
            if (!currentDetId && state) {
                const conn = state.connections.find(c => c.toNode === node.id && (c.toPort === 'detonator' || c.toPort === 'trigger'));
                if (conn) currentDetId = conn.fromNode;
            }

            let found = false;
            detNodes.forEach(det => {
                const opt = document.createElement('option');
                opt.value = det.id;
                opt.textContent = `${det.parameters?.name || det.type} [${det.id.substring(0, 8)}]`;
                if (det.id === currentDetId) {
                    opt.selected = true;
                    found = true;
                }
                select.appendChild(opt);
            });

            if (!found && currentDetId) {
                const opt = document.createElement('option');
                opt.value = currentDetId;
                opt.textContent = `External Detonator [${currentDetId.substring(0, 8)}]`;
                opt.selected = true;
                select.appendChild(opt);
            }

            select.addEventListener('change', () => {
                const newDetId = select.value;
                this.updateNodeParam(node, 'connected_detonators', newDetId);
                this.syncDetonatorConnection(node.id, newDetId);
            });

            return select;
        }

        if (key === 'target_domain' && (node.type === 'Charge3D' || node.type === 'Charge2D' || node.type === 'Charge1D' || node.type === 'DetonatorLocation' || node.type === 'DetonatorLocation3D' || node.type === 'TriggerLocation' || node.type === 'TriggerLocation3D')) {
            const select = document.createElement('select');
            select.className = 'property-select';
            select.id = `param-input-${node.id}-${key}`;

            const defOption = document.createElement('option');
            defOption.value = '';
            defOption.textContent = '(None / Disconnected)';
            select.appendChild(defOption);

            const state = this.stateManager.getCurrentState();
            const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
            const candidateNodes = owningModel ? owningModel.nodes : (state ? state.nodes : []);
            const isCharge = node.type.startsWith('Charge');
            const targetSolvers = candidateNodes.filter(n => {
                if (node.type === 'Charge1D') return n.type === 'CFDSolver';
                if (node.type === 'Charge2D') return n.type === 'CFDSolver2D';
                if (node.type === 'Charge3D') return n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain';
                const is3D = node.type === 'DetonatorLocation3D' || node.type === 'TriggerLocation3D';
                return is3D ? ['MPMDomain3D', 'SPHDomain3D', 'CFDSolver3D', 'MarineHarbourDomain', 'FEMDomain3D'].includes(n.type) : ['MPMDomain2D', 'CFDSolver2D', 'CFDSolver'].includes(n.type);
            });

            const targetPort = isCharge ? 'charge' : 'detonator';
            let currentSolverId = node.parameters['target_domain'] || '';
            if (!currentSolverId && state) {
                const conn = state.connections.find(c => c.fromNode === node.id && (c.toPort === targetPort || c.toPort === 'explosive' || c.toPort === 'trigger' || c.toPort === 'detonator'));
                if (conn) currentSolverId = conn.toNode;
            }

            let found = false;
            targetSolvers.forEach(solver => {
                const opt = document.createElement('option');
                opt.value = solver.id;
                opt.textContent = `${solver.parameters?.name || solver.type} [${solver.id.substring(0, 8)}]`;
                if (solver.id === currentSolverId) {
                    opt.selected = true;
                    found = true;
                }
                select.appendChild(opt);
            });

            if (!found && currentSolverId) {
                const opt = document.createElement('option');
                opt.value = currentSolverId;
                opt.textContent = `External Domain [${currentSolverId.substring(0, 8)}]`;
                opt.selected = true;
                select.appendChild(opt);
            }

            select.addEventListener('change', () => {
                const newSolverId = select.value;
                this.updateNodeParam(node, 'target_domain', newSolverId);
                if (state) {
                    state.connections = state.connections.filter(c => !(c.fromNode === node.id && (c.toPort === 'trigger' || c.toPort === 'detonator' || c.toPort === 'charge' || c.toPort === 'explosive')));
                    if (newSolverId) {
                        state.connections.push({
                            fromNode: node.id,
                            fromPort: targetPort,
                            toNode: newSolverId,
                            toPort: targetPort
                        });
                    }
                    if (owningModel) {
                        this.stateManager.setModelStatus(owningModel.id, 'UNINITIALIZED');
                    }
                    this.stateManager.pushState(state);
                }
            });

            return select;
        }

        if (key === 'target_domain' && (node.type === 'MPMObject3D' || node.type === 'SPHObject3D' || node.type === 'MPMObject2D' || node.type === 'MPMContactCoupler3D' || node.type === 'FEMObject3D' || node.type === 'LSDynaImporter3D' || node.type === 'FEMBeam3D' || node.type === 'FEMRebar3D')) {
            const select = document.createElement('select');
            select.className = 'property-select';
            select.id = `param-input-${node.id}-${key}`;

            const defOption = document.createElement('option');
            defOption.value = '';
            defOption.textContent = '(None / Disconnected)';
            select.appendChild(defOption);

            const state = this.stateManager.getCurrentState();
            const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
            const candidateNodes = owningModel ? owningModel.nodes : (state ? state.nodes : []);
            const isMPM3D = node.type === 'MPMObject3D' || node.type === 'SPHObject3D';
            const isMPM2D = node.type === 'MPMObject2D';
            const isCoupler3D = node.type === 'MPMContactCoupler3D';
            const targetDomains = candidateNodes.filter(n => isCoupler3D ? (n.type === 'MPMDomain3D' || n.type === 'SPHDomain3D' || n.type === 'MarineHarbourDomain') : (isMPM3D ? (n.type === 'MPMDomain3D' || n.type === 'SPHDomain3D' || n.type === 'MPMContactCoupler3D' || n.type === 'MarineHarbourDomain') : (isMPM2D ? n.type === 'MPMDomain2D' : (n.type === 'FEMDomain3D' || n.type === 'MarineHarbourDomain'))));

            let currentDomId = node.parameters['target_domain'] || '';
            if (!currentDomId && state) {
                const conn = state.connections.find(c => c.fromNode === node.id && (c.toPort === 'mesh' || c.toPort === 'objects' || c.toPort === 'couplers' || c.toPort === 'mpm_objects' || c.toPort === 'fem_objects' || c.toPort === 'parts'));
                if (conn) currentDomId = conn.toNode;
            }

            let found = false;
            targetDomains.forEach(dom => {
                const opt = document.createElement('option');
                opt.value = dom.id;
                opt.textContent = `${dom.parameters?.name || dom.type} [${dom.id.substring(0, 8)}]`;
                if (dom.id === currentDomId) {
                    opt.selected = true;
                    found = true;
                }
                select.appendChild(opt);
            });

            if (!found && currentDomId) {
                const opt = document.createElement('option');
                opt.value = currentDomId;
                opt.textContent = `External Domain [${currentDomId.substring(0, 8)}]`;
                opt.selected = true;
                select.appendChild(opt);
            }

            select.addEventListener('change', () => {
                const newDomId = select.value;
                this.updateNodeParam(node, 'target_domain', newDomId);
                if (state) {
                    const isFEMChild = ['FEMObject3D', 'FEMBeam3D', 'FEMRebar3D', 'LSDynaImporter3D'].includes(node.type);
                    state.connections = state.connections.filter(c => !(c.fromNode === node.id && (c.toPort === 'mesh' || c.toPort === 'objects' || c.toPort === 'couplers' || c.toPort === 'mpm_objects' || c.toPort === 'fem_objects' || c.toPort === 'elements' || c.toPort === 'parts' || c.toPort === 'in')));
                    if (newDomId) {
                        const targetDom = candidateNodes.find(n => n.id === newDomId);
                        const toPort = (targetDom?.type === 'FEMDomain3D')
                            ? 'mesh'
                            : (node.type === 'MPMContactCoupler3D' ? 'couplers' : (targetDom?.type === 'MarineHarbourDomain' && isFEMChild ? 'elements' : 'objects'));
                        state.connections.push({
                            fromNode: node.id,
                            fromPort: 'out',
                            toNode: newDomId,
                            toPort: toPort
                        });
                    }
                    if (owningModel) {
                        this.stateManager.setModelStatus(owningModel.id, 'UNINITIALIZED');
                    }
                    this.stateManager.pushState(state);
                }
            });

            return select;
        }

        if (key === 'source_model_id' && (node.type === 'RemapNode' || node.type === 'Remap1DTo2DNode' || node.type === 'Remap1DTo3DNode' || node.type === 'Remap2DTo3DNode' || node.type === 'Remap3DTo3DNode')) {
            const select = document.createElement('select');
            select.className = 'property-select';
            select.id = `param-input-${node.id}-${key}`;

            const autoOption = document.createElement('option');
            autoOption.value = '';
            autoOption.textContent = '(None / Disconnected)';
            select.appendChild(autoOption);

            const allModels = this.stateManager.getAllModels();
            const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
            const is3Dto3D = node.type === 'Remap3DTo3DNode';
            const is2Dto3D = node.type === 'Remap2DTo3DNode';
            const sourceDim = is3Dto3D ? '3D' : (is2Dto3D ? '2D' : '1D');

            if (!is2Dto3D && !is3Dto3D && owningModel) {
                const createOpt = document.createElement('option');
                createOpt.value = '__create_new_1d_source__';
                createOpt.textContent = '✨ + Create & Wire 1D Spherical Source Stage...';
                select.appendChild(createOpt);
            }

            const candidateModels = allModels.filter(m => {
                if (owningModel && m.id === owningModel.id) return false;
                return m.nodes.some(n => is3Dto3D ? (n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain') : (is2Dto3D ? n.type === 'CFDSolver2D' : n.type === 'CFDSolver'));
            });

            const currentModelId = node.parameters?.source_model_id || '';

            candidateModels.forEach(m => {
                const opt = document.createElement('option');
                opt.value = m.id;
                opt.textContent = `[${sourceDim}] ${m.name || m.id}`;
                if (m.id === currentModelId) opt.selected = true;
                select.appendChild(opt);
            });

            select.addEventListener('change', () => {
                const newModelId = select.value;
                if (newModelId === '__create_new_1d_source__' && owningModel) {
                    const created = this.stateManager.createAndWire1DSourceStageForRemap(owningModel.id, node.id);
                    if (created) {
                        this.render(true);
                    }
                    return;
                }
                node.parameters['source_model_id'] = newModelId;
                this.stateManager.updateNodeParameters(node.id, { source_model_id: newModelId });
                const ws = this.stateManager.getActiveWorkspace();
                const state = this.stateManager.getCurrentState();
                if (ws && ws.connections) {
                    ws.connections = ws.connections.filter(c => c.toNode !== node.id);
                }
                if (state) {
                    state.connections = state.connections.filter(c => !(c.toNode === node.id && (c.toPort === 'in' || c.toPort === 'telemetry')));
                }
                if (newModelId) {
                    const srcM = allModels.find(m => m.id === newModelId);
                    const srcSolver = srcM?.nodes.find(n => is3Dto3D ? (n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain') : (is2Dto3D ? n.type === 'CFDSolver2D' : n.type === 'CFDSolver'));
                    if (srcSolver && ws) {
                        if (!ws.connections) ws.connections = [];
                        ws.connections.push({
                            fromNode: srcSolver.id,
                            fromPort: 'telemetry',
                            toNode: node.id,
                            toPort: 'in'
                        });
                    }
                    // Auto-sync connected target solver init_mode to From1D / From2D / From3D
                    if (owningModel) {
                        const is3D = node.type === 'Remap1DTo3DNode' || node.type === 'Remap2DTo3DNode' || node.type === 'Remap3DTo3DNode';
                        const desiredInitMode = is3Dto3D ? 'From3D' : (is2Dto3D ? 'From2D' : 'From1D');
                        const linkedSolver = owningModel.nodes.find(n =>
                            n.id === node.parameters?.target_solver ||
                            (is3D ? (n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain') : n.type === 'CFDSolver2D')
                        );
                        if (linkedSolver && (linkedSolver.type !== 'MarineHarbourDomain' || linkedSolver.parameters?.init_mode !== 'Hydrostatic_Stratified_3D')) {
                            this.stateManager.updateNodeParameters(linkedSolver.id, { init_mode: desiredInitMode, remap: node.id });
                        }
                    }
                }
                if (owningModel) {
                    this.stateManager.setModelStatus(owningModel.id, 'UNINITIALIZED');
                }
                if (state) {
                    this.stateManager.pushState(state);
                }
                this.stateManager.notifyChange();
                this.render();
            });
            return select;
        }

        if (key === 'target_solver' && (node.type === 'RemapNode' || node.type === 'Remap1DTo2DNode' || node.type === 'Remap1DTo3DNode' || node.type === 'Remap2DTo3DNode' || node.type === 'Remap3DTo3DNode')) {
            const select = document.createElement('select');
            select.className = 'property-select';
            select.id = `param-input-${node.id}-${key}`;

            const defOption = document.createElement('option');
            defOption.value = '';
            defOption.textContent = '(None / Disconnected)';
            select.appendChild(defOption);

            const state = this.stateManager.getCurrentState();
            const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
            const candidateNodes = owningModel ? owningModel.nodes : (state ? state.nodes : []);
            const is3D = node.type === 'Remap1DTo3DNode' || node.type === 'Remap2DTo3DNode' || node.type === 'Remap3DTo3DNode';
            const is2Dto3D = node.type === 'Remap2DTo3DNode';
            const is3Dto3D = node.type === 'Remap3DTo3DNode';
            const targetSolvers = candidateNodes.filter(n => is3D ? (n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain') : n.type === 'CFDSolver2D');

            let currentSolverId = node.parameters?.target_solver || '';
            if (!currentSolverId && state) {
                const conn = state.connections.find(c => (c.fromNode === node.id && (c.toPort === 'remap' || c.toPort === 'in')) || (c.toNode === node.id && c.toPort === 'remap'));
                if (conn) currentSolverId = conn.toNode === node.id ? conn.fromNode : conn.toNode;
            }

            targetSolvers.forEach(solver => {
                const opt = document.createElement('option');
                opt.value = solver.id;
                opt.textContent = `${solver.parameters?.name || solver.type} [${solver.id.substring(0, 8)}]`;
                if (solver.id === currentSolverId) opt.selected = true;
                select.appendChild(opt);
            });

            select.addEventListener('change', () => {
                const newSolverId = select.value;
                node.parameters['target_solver'] = newSolverId;
                this.stateManager.updateNodeParameters(node.id, { target_solver: newSolverId });
                if (state) {
                    state.connections = state.connections.filter(c => !(c.fromNode === node.id && (c.toPort === 'remap' || c.toPort === 'in')));
                    if (newSolverId) {
                        state.connections.push({
                            fromNode: node.id,
                            fromPort: 'remap',
                            toNode: newSolverId,
                            toPort: 'remap'
                        });
                        const solverObj = candidateNodes.find(n => n.id === newSolverId);
                        if (solverObj) {
                            const desiredInitMode = is3Dto3D ? 'From3D' : (is2Dto3D ? 'From2D' : 'From1D');
                            const updates: Record<string, any> = { remap: node.id };
                            if (solverObj.type !== 'MarineHarbourDomain' || solverObj.parameters?.init_mode !== 'Hydrostatic_Stratified_3D') {
                                updates.init_mode = desiredInitMode;
                            }
                            this.stateManager.updateNodeParameters(solverObj.id, updates);
                        }
                    }
                    if (owningModel) {
                        this.stateManager.setModelStatus(owningModel.id, 'UNINITIALIZED');
                    }
                    this.stateManager.pushState(state);
                }
                this.stateManager.notifyChange();
            });

            return select;
        }

        if (key === 'domain_mesh' && ['CFDSolver', 'CFDSolver2D', 'CFDSolver3D', 'MarineHarbourDomain'].includes(node.type)) {
            const select = document.createElement('select');
            select.className = 'property-select';
            select.id = `param-input-${node.id}-${key}`;

            const defOption = document.createElement('option');
            defOption.value = '';
            defOption.textContent = '(None / Disconnected)';
            select.appendChild(defOption);

            const state = this.stateManager.getCurrentState();
            const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
            const candidateNodes = owningModel ? owningModel.nodes : (state ? state.nodes : []);
            const meshNodes = candidateNodes.filter(n => {
                if (node.type === 'CFDSolver') return n.type === 'DomainMesh';
                if (node.type === 'CFDSolver2D') return isDomainMesh2DNode(n.type);
                return isDomainMesh3DNode(n.type);
            });

            let currentMeshId = node.parameters['domain_mesh'] || '';
            if (!currentMeshId && state) {
                const conn = state.connections.find(c =>
                    (c.toNode === node.id && c.toPort === 'mesh') ||
                    (c.fromNode === node.id && c.fromPort === 'mesh')
                );
                if (conn) currentMeshId = conn.toNode === node.id ? conn.fromNode : conn.toNode;
            }

            let found = false;
            meshNodes.forEach(mNode => {
                const opt = document.createElement('option');
                opt.value = mNode.id;
                const meshSummary = mNode.type === 'DomainMesh'
                    ? `R=${mNode.parameters?.domain_radius ?? 1.0}m, dx=${mNode.parameters?.cell_size ?? 0.001}m`
                    : `dx=${mNode.parameters?.cell_size ?? 0.01}m`;
                opt.textContent = `${mNode.parameters?.name || mNode.type} [${mNode.id.substring(0, 8)}] (${meshSummary})`;
                if (mNode.id === currentMeshId) {
                    opt.selected = true;
                    found = true;
                }
                select.appendChild(opt);
            });

            if (!found && currentMeshId) {
                const opt = document.createElement('option');
                opt.value = currentMeshId;
                opt.textContent = `External Mesh [${currentMeshId.substring(0, 8)}]`;
                opt.selected = true;
                select.appendChild(opt);
            }

            select.addEventListener('change', () => {
                const newMeshId = select.value;
                this.updateNodeParam(node, 'domain_mesh', newMeshId);
                if (state) {
                    state.connections = state.connections.filter(c =>
                        !(c.toNode === node.id && c.toPort === 'mesh') &&
                        !(c.fromNode === node.id && c.fromPort === 'mesh')
                    );
                    if (newMeshId) {
                        const meshObj = candidateNodes.find(n => n.id === newMeshId);
                        const fromPort = meshObj?.type === 'DomainMesh' ? 'out' : 'mesh';
                        state.connections.push({
                            fromNode: newMeshId,
                            fromPort,
                            toNode: node.id,
                            toPort: 'mesh'
                        });
                    }
                    if (owningModel) {
                        this.stateManager.setModelStatus(owningModel.id, 'UNINITIALIZED');
                    }
                    this.stateManager.pushState(state);
                }
            });

            return select;
        }

        if (key === 'ambient_air_material' && ['CFDSolver', 'CFDSolver2D', 'CFDSolver3D', 'MarineHarbourDomain'].includes(node.type)) {
            const select = document.createElement('select');
            select.className = 'property-select';
            select.id = `param-input-${node.id}-${key}`;

            const defOption = document.createElement('option');
            defOption.value = '';
            defOption.textContent = '(None / Disconnected)';
            select.appendChild(defOption);

            const state = this.stateManager.getCurrentState();
            const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
            const candidateNodes = owningModel ? owningModel.nodes : (state ? state.nodes : []);
            const matNodes = candidateNodes.filter(n => n.type === 'Material');

            let currentMatId = node.parameters['ambient_air_material'] || '';
            if (!currentMatId && state) {
                const conn = state.connections.find(c => (c.toNode === node.id && (c.toPort === 'air' || c.toPort === 'ambient_air')) || (c.fromNode === node.id && (c.fromPort === 'air' || c.fromPort === 'ambient_air')));
                if (conn) currentMatId = conn.toNode === node.id ? conn.fromNode : conn.toNode;
            }

            let found = false;
            matNodes.forEach(mat => {
                const opt = document.createElement('option');
                opt.value = mat.id;
                const matSummary = formatMaterialSummary(mat);
                opt.textContent = `${(mat as any).name || mat.parameters?.name || mat.type} [${mat.id.substring(0, 8)}] (${matSummary})`;
                if (mat.id === currentMatId) {
                    opt.selected = true;
                    found = true;
                }
                select.appendChild(opt);
            });

            if (!found && currentMatId) {
                const opt = document.createElement('option');
                opt.value = currentMatId;
                opt.textContent = `External Material [${currentMatId.substring(0, 8)}]`;
                opt.selected = true;
                select.appendChild(opt);
            }

            select.addEventListener('change', () => {
                const newMatId = select.value;
                this.updateNodeParam(node, 'ambient_air_material', newMatId);
                if (state) {
                    state.connections = state.connections.filter(c => !(c.toNode === node.id && (c.toPort === 'air' || c.toPort === 'ambient_air')));
                    if (newMatId) {
                        state.connections.push({
                            fromNode: newMatId,
                            fromPort: 'air',
                            toNode: node.id,
                            toPort: 'air'
                        });
                    }
                    if (owningModel) {
                        this.stateManager.setModelStatus(owningModel.id, 'UNINITIALIZED');
                    }
                    this.stateManager.pushState(state);
                }
            });

            return select;
        }

        if (key === 'explosive_charge' && ['CFDSolver', 'CFDSolver2D', 'CFDSolver3D', 'MarineHarbourDomain'].includes(node.type)) {
            const select = document.createElement('select');
            select.className = 'property-select';
            select.id = `param-input-${node.id}-${key}`;

            const defOption = document.createElement('option');
            defOption.value = '';
            defOption.textContent = '(None / Disconnected)';
            select.appendChild(defOption);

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

            let found = false;
            chargeNodes.forEach(chg => {
                const opt = document.createElement('option');
                opt.value = chg.id;
                opt.textContent = `${chg.parameters?.name || chg.type} [${chg.id.substring(0, 8)}] (${chg.parameters?.charge_mass ?? '0.85'} kg)`;
                if (chg.id === currentChgId) {
                    opt.selected = true;
                    found = true;
                }
                select.appendChild(opt);
            });

            if (!found && currentChgId) {
                const opt = document.createElement('option');
                opt.value = currentChgId;
                opt.textContent = `External Charge [${currentChgId.substring(0, 8)}]`;
                opt.selected = true;
                select.appendChild(opt);
            }

            select.addEventListener('change', () => {
                const newChgId = select.value;
                this.updateNodeParam(node, 'explosive_charge', newChgId);
                if (state) {
                    state.connections = state.connections.filter(c => !(c.toNode === node.id && (c.toPort === 'charge' || c.toPort === 'explosive')));
                    if (newChgId) {
                        state.connections.push({
                            fromNode: newChgId,
                            fromPort: 'charge',
                            toNode: node.id,
                            toPort: 'charge'
                        });
                    }
                    if (owningModel) {
                        this.stateManager.setModelStatus(owningModel.id, 'UNINITIALIZED');
                    }
                    this.stateManager.pushState(state);
                }
            });

            return select;
        }

        if (key === 'ambient_air_target' && node.type === 'Material') {
            const select = document.createElement('select');
            select.className = 'property-select';
            select.id = `param-input-${node.id}-${key}`;

            const defOption = document.createElement('option');
            defOption.value = '';
            defOption.textContent = '(None / Disconnected)';
            select.appendChild(defOption);

            const state = this.stateManager.getCurrentState();
            const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
            const candidateNodes = owningModel ? owningModel.nodes : (state ? state.nodes : []);
            const cfdSolvers = candidateNodes.filter(n => ['CFDSolver', 'CFDSolver2D', 'CFDSolver3D', 'MarineHarbourDomain'].includes(n.type));

            let currentSolverId = node.parameters['ambient_air_target'] || '';
            if (!currentSolverId && state) {
                const conn = state.connections.find(c => (c.fromNode === node.id && c.toPort === 'air') || (c.toNode === node.id && c.fromPort === 'air'));
                if (conn) currentSolverId = conn.toNode === node.id ? conn.fromNode : conn.toNode;
            }

            let found = false;
            cfdSolvers.forEach(solver => {
                const opt = document.createElement('option');
                opt.value = solver.id;
                opt.textContent = `${solver.parameters?.name || solver.type} [${solver.id.substring(0, 8)}]`;
                if (solver.id === currentSolverId) {
                    opt.selected = true;
                    found = true;
                }
                select.appendChild(opt);
            });

            if (!found && currentSolverId) {
                const opt = document.createElement('option');
                opt.value = currentSolverId;
                opt.textContent = `External Solver [${currentSolverId.substring(0, 8)}]`;
                opt.selected = true;
                select.appendChild(opt);
            }

            select.addEventListener('change', () => {
                const newSolverId = select.value;
                this.updateNodeParam(node, 'ambient_air_target', newSolverId);
                if (state) {
                    state.connections = state.connections.filter(c => !((c.fromNode === node.id || c.toNode === node.id) && (c.toPort === 'air' || c.fromPort === 'air')));
                    if (newSolverId) {
                        state.connections = state.connections.filter(c => !(c.toNode === newSolverId && c.toPort === 'air'));
                        state.connections.push({
                            fromNode: node.id,
                            fromPort: 'air',
                            toNode: newSolverId,
                            toPort: 'air'
                        });
                    }
                    if (owningModel) {
                        this.stateManager.setModelStatus(owningModel.id, 'UNINITIALIZED');
                    }
                    this.stateManager.pushState(state);
                }
            });

            return select;
        }

        if (key === 'water_target' && node.type === 'Material') {
            const select = document.createElement('select');
            select.className = 'property-select';
            select.id = `param-input-${node.id}-${key}`;

            const defOption = document.createElement('option');
            defOption.value = '';
            defOption.textContent = '(None / Disconnected)';
            select.appendChild(defOption);

            const state = this.stateManager.getCurrentState();
            const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
            const candidateNodes = owningModel ? owningModel.nodes : (state ? state.nodes : []);
            const undexSolvers = candidateNodes.filter(n => ['MarineHarbourDomain', 'CFDSolver3D'].includes(n.type));

            let currentSolverId = node.parameters['water_target'] || '';
            if (!currentSolverId && state) {
                const conn = state.connections.find(c => 
                    (c.fromNode === node.id && (c.toPort === 'water' || c.toPort === 'seawater')) ||
                    (c.toNode === node.id && (c.fromPort === 'water' || c.fromPort === 'seawater'))
                );
                if (conn) currentSolverId = conn.fromNode === node.id ? conn.toNode : conn.fromNode;
            }

            let found = false;
            undexSolvers.forEach(solver => {
                const opt = document.createElement('option');
                opt.value = solver.id;
                opt.textContent = `${solver.parameters?.name || solver.type} [${solver.id.substring(0, 8)}]`;
                if (solver.id === currentSolverId) {
                    opt.selected = true;
                    found = true;
                }
                select.appendChild(opt);
            });

            if (!found && currentSolverId) {
                const opt = document.createElement('option');
                opt.value = currentSolverId;
                opt.textContent = `External Solver [${currentSolverId.substring(0, 8)}]`;
                opt.selected = true;
                select.appendChild(opt);
            }

            select.addEventListener('change', () => {
                const newSolverId = select.value;
                this.updateNodeParam(node, 'water_target', newSolverId);
                this.syncWaterTargetDomain(node.id, newSolverId);
            });

            return select;
        }

        const matType = node.parameters['material_type'];
        let currentMatModel = node.parameters['material_model'];
        if (matType === 'JWL Charge') {
            currentMatModel = 'JWL Detonation Gas';
        } else if (matType === 'Ideal Gas Charge') {
            currentMatModel = 'Ideal Gas Charge';
        } else if (matType === 'Air') {
            currentMatModel = 'Ideal Gas';
        } else if (!currentMatModel) {
            currentMatModel = 'Hypoelastic';
        }
        const dynamicPresets = (node.type === 'Material') 
            ? getPresetsForConstitutiveModel(currentMatModel) 
            : [...MPM_MATERIAL_PRESET_NAMES];

        const dropdowns: Record<string, string[]> = {
            'preset': dynamicPresets,
            'material_model': getConstitutiveModels(),
            'solid_model': ['Mie-Grüneisen Shock Reactant', 'Davis Solid Reactant', 'Unreacted JWL (Lee-Tarver)'],
            'mixture_rule': ['Pressure Equilibrium (Volume Additive)', 'Linear Blend'],
            'burn_model': ['Programmed Wavefront Burn', 'Lee-Tarver 3-Stage ODE', 'CREST Shock Entropy Kinetics'],
            'product_model': ['JWL Product Gas', 'Davis Detonation Product'],
            'rebar_formulation': ['TimoshenkoBeam3D', 'AxialTruss1D'],
            'beam_formulation': ['TimoshenkoBeam3D', 'AxialTruss1D'],
            'beamQuantity': ['plasticStrain', 'vonMises', 'momentOrForce', 'velocity', 'damage'],
            'beamColormap': ['rainbow', 'rainbow-blended-white', 'plasma', 'viridis', 'turbo', 'coolwarm', 'cividis', 'grayscale'],
            'mpmParticleQuantity': ['vonMises', 'plastic_strain', 'damage', 'cluster_id', 'pressure', 'velocity', 'density', 'has_failed', 'object_id'],
            'mpmParticleColormap': ['rainbow', 'rainbow-blended-white', 'plasma', 'viridis', 'turbo', 'coolwarm', 'cividis', 'grayscale'],
            'mpmParticleRenderMode': ['auto', 'points', 'spheres'],
            'femQuantity': ['vonMises', 'plasticStrain', 'pressure', 'velocity', 'damage'],
            'femColormap': ['rainbow', 'rainbow-blended-white', 'plasma', 'viridis', 'turbo', 'coolwarm', 'cividis', 'grayscale'],
            'coupling_scheme': ['Two-Way Staggered', 'Sub-Cycling'],
            'pressure_integration': ['2x2 Gauss Quadrature', '1-Point Centroid'],
            'uncovering_method': ['Conservative IDW + Vacuum Cavity', 'Ghost-Fluid Standard'],
            'telemetry_mode': ['Enabled', 'Throttled (1 Hz)', 'Throttled (0.2 Hz)', 'Disabled'],
            'enable_gauges': ['Enabled', 'Disabled'],
            'enable_vtk': ['Disabled', 'Enabled'],
            'shape': ['box', 'sphere', 'cylinder'],
            'mesh_type': ['regular', 'amr'],
            'amr_tile_size': ['8', '16'],
            'dimension': ['1D', '2D', '3D'],
            'x_min_bc': ['Reflecting', 'Transmitting', 'Terminate', 'Periodic', 'Inflow', 'Lysmer', 'Sticky', 'FreeSlip'],
            'x_max_bc': ['Reflecting', 'Transmitting', 'Terminate', 'Periodic', 'Inflow', 'Lysmer', 'Sticky', 'FreeSlip'],
            'y_min_bc': ['Reflecting', 'Transmitting', 'Terminate', 'Periodic', 'Inflow', 'Lysmer', 'Sticky', 'FreeSlip'],
            'y_max_bc': ['Reflecting', 'Transmitting', 'Terminate', 'Periodic', 'Inflow', 'Lysmer', 'Sticky', 'FreeSlip'],
            'z_min_bc': ['Reflecting', 'Transmitting', 'Terminate', 'Periodic', 'Inflow', 'Lysmer', 'Sticky', 'FreeSlip'],
            'z_max_bc': ['Reflecting', 'Transmitting', 'Terminate', 'Periodic', 'Inflow', 'Lysmer', 'Sticky', 'FreeSlip'],
            'left_bc': node.type === 'DomainMesh' ? ['Reflecting'] : ['Reflecting', 'Transmitting', 'Terminate', 'Periodic', 'Inflow', 'Lysmer', 'Sticky', 'FreeSlip'],
            'right_bc': node.type === 'DomainMesh' ? ['Transmitting', 'Reflecting', 'Terminate'] : ['Reflecting', 'Transmitting', 'Terminate', 'Periodic', 'Inflow', 'Lysmer', 'Sticky', 'FreeSlip'],
            'bc_x_min': node.type === 'SPHDomain3D' ? [...SPH_DISCRETE_OPTIONS.boundary_condition] : ['Infinite', 'Reflecting', 'Transmitting', 'RigidWall', 'Terminate', 'Periodic', 'Inflow', 'Lysmer', 'Sticky', 'FreeSlip'],
            'bc_x_max': node.type === 'SPHDomain3D' ? [...SPH_DISCRETE_OPTIONS.boundary_condition] : ['Infinite', 'Reflecting', 'Transmitting', 'RigidWall', 'Terminate', 'Periodic', 'Inflow', 'Lysmer', 'Sticky', 'FreeSlip'],
            'bc_y_min': node.type === 'SPHDomain3D' ? [...SPH_DISCRETE_OPTIONS.boundary_condition] : ['Infinite', 'Reflecting', 'Transmitting', 'RigidWall', 'Terminate', 'Periodic', 'Inflow', 'Lysmer', 'Sticky', 'FreeSlip'],
            'bc_y_max': node.type === 'SPHDomain3D' ? [...SPH_DISCRETE_OPTIONS.boundary_condition] : ['Infinite', 'Reflecting', 'Transmitting', 'RigidWall', 'Terminate', 'Periodic', 'Inflow', 'Lysmer', 'Sticky', 'FreeSlip'],
            'bc_r_min': ['Reflecting', 'Transmitting', 'Terminate', 'Periodic', 'Inflow', 'Lysmer', 'Sticky', 'FreeSlip'],
            'bc_r_max': ['Reflecting', 'Transmitting', 'Terminate', 'Periodic', 'Inflow', 'Lysmer', 'Sticky', 'FreeSlip'],
            'bc_z_min': node.type === 'SPHDomain3D' ? [...SPH_DISCRETE_OPTIONS.boundary_condition] : ['Infinite', 'Reflecting', 'Transmitting', 'RigidWall', 'Terminate', 'Periodic', 'Inflow', 'Lysmer', 'Sticky', 'FreeSlip'],
            'bc_z_max': node.type === 'SPHDomain3D' ? [...SPH_DISCRETE_OPTIONS.boundary_condition] : ['Infinite', 'Reflecting', 'Transmitting', 'RigidWall', 'Terminate', 'Periodic', 'Inflow', 'Lysmer', 'Sticky', 'FreeSlip'],
            'coordinate_system': ['Axisymmetric', 'Cartesian'],
            'device': (node.type === 'SPHDomain3D' || node.type === 'MPMDomain3D') ? ['gpu', 'cpu'] : ['cuda', 'cpu'],
            'precision': node.type === 'SPHDomain3D' ? [...SPH_DISCRETE_OPTIONS.precision] : ['single', 'double'],
            'kernel_type': [...SPH_DISCRETE_OPTIONS.kernel_type],
            'gradient_correction': [...SPH_DISCRETE_OPTIONS.gradient_correction],
            'time_integrator': [...SPH_DISCRETE_OPTIONS.time_integrator],
            'ale_mode': [...SPH_DISCRETE_OPTIONS.ale_mode],
            'ale_mode_override': [...SPH_DISCRETE_OPTIONS.ale_mode_override],
            'integration_scheme': ['OnePointFB', 'OnePointKF', 'FullGauss8', 'SelectiveReduced'],
            'hourglass_model': ['FlanaganBelytschkoStiffness', 'FlanaganBelytschkoViscous', 'KosloffFrazier'],
            'erosion_source': ['Inherit Material', 'Override Object'],
            'contact_search_method': ['Hierarchical Octave Hash Grid', 'Linear BVH (Morton Code)', 'Element Pinball (Eroding Self-Contact)'],
            'trigger_type': ['Step Interval', 'Time Interval'],
            'composition': [...Object.keys(EXPLOSIVE_PRESETS).sort(), 'Custom'],
            'init_mode': node.type === 'CFDSolver'
                ? ['Multi-Material JWL', 'Ideal Gas']
                : ((node.type === 'CFDSolver3D' || node.type === 'MarineHarbourDomain') ? ['From1D', 'From2D', 'From3D', 'Multi-Material JWL', 'Ideal Gas', 'Hydrostatic_Stratified_3D'] : ['From1D', 'Multi-Material JWL', 'Ideal Gas']),
            'flux_scheme': node.type === 'SPHDomain3D' ? [...SPH_DISCRETE_OPTIONS.flux_scheme] : ['AUSM+', 'Rusanov'],
            'spatial_order': ['1', '2', '3', '5'],
            'temporal_order': ['2', '3', '4'],
            'plot_stride': ['1', '2', '5', '10', '20', '50', '100'],
            'charge_shape': node.type === 'Charge3D' ? ['Sphere', 'Cylinder', 'Block'] : ['Sphere', 'Cylinder'],
            'material_type': ['Air', 'JWL Charge', 'Ideal Gas Charge'],
            'colormap': ['rainbow', 'rainbow-blended-white', 'turbo', 'plasma', 'viridis', 'inferno', 'magma', 'jet', 'coolwarm', 'cividis', 'grayscale'],
            'stl_colormap': ['rainbow', 'rainbow-blended-white', 'turbo', 'plasma', 'viridis', 'inferno', 'magma', 'jet', 'coolwarm', 'cividis', 'grayscale'],
            'stl_quantity': ['pressure', 'density', 'velocity', 'energy', 'species1', 'species2', 'species3', 'peak_overpressure', 'peak_impulse'],
            'stl_sampling_mode': ['nearest', 'linear'],
            'obstacles_colormap': ['rainbow', 'rainbow-blended-white', 'turbo', 'plasma', 'viridis', 'inferno', 'magma', 'jet', 'coolwarm', 'cividis', 'grayscale'],
            'obstacles_quantity': ['pressure', 'density', 'velocity', 'energy', 'species1', 'species2', 'species3', 'peak_overpressure', 'peak_impulse'],
            'gauge_quantity': ['pressure', 'velocity', 'peak_overpressure', 'status'],
            'refresh_rate': ['0.016', '0.033', '0.05', '0.1', '0.2', '0.5', '1.0', '2.0', '5.0', '10.0', '20.0', '50.0', '100.0', '1000.0'],
            'ascii_delimiter': ['Comma', 'Tab', 'Space'],
            'vtk_format': ['Binary', 'XDMF + HDF5', 'ASCII'],
            'compression_level': ['1', '3', '6', '9'],
            'float_precision': ['12-bit Mantissa (~4 sig. digits)', '16-bit Mantissa (~5 sig. digits)', 'Full 23-bit Float32 (Lossless)'],
            'mpm_topology': ['Individual Vertices', 'Single PolyVertex', 'Zero-Cell Point Cloud'],
            'voxelization_method': (node.type === 'MPMObject3D' || node.type === 'SPHObject3D') ? ['watertight_raycast', 'winding_number'] : ['watertight_floodfill', 'watertight_raycast', 'thin_shell', 'winding_number'],
            'origin_mode': node.type === 'FEMObject3D' ? ['Center', 'CAD Origin'] : ['CAD Origin', 'Center'],
            'colorbar_source': ['slice', 'mpm', 'obstacles', 'stl'],
            'transfer_scheme': (node.type === 'Material') ? [...TRANSFER_SCHEME_OPTIONS_INHERITING] : [...TRANSFER_SCHEME_OPTIONS_EXPLICIT],
            'particle_distribution': (node.type === 'MPMObject3D' || node.type === 'SPHObject3D' || node.type === 'MPMObject2D') ? [...PARTICLE_DISTRIBUTION_OPTIONS_INHERITING] : [...PARTICLE_DISTRIBUTION_OPTIONS_EXPLICIT],
            'boundary_filling': (node.type === 'MPMObject3D' || node.type === 'SPHObject3D' || node.type === 'MPMObject2D') ? [...BOUNDARY_FILLING_OPTIONS_INHERITING] : [...BOUNDARY_FILLING_OPTIONS_EXPLICIT],
            'velocity_scheme': ['APIC', 'PIC', 'FLIP'],
            'smooth_plastic_strain': (node.type === 'Material') ? ['Default', 'Enabled', 'Disabled'] : (node.type === 'SPHDomain3D' ? undefined as any : ['Enabled', 'Disabled']),
            'contact_method': ['Single-Velocity', 'Discrete Element (DEM)', 'Multi-Velocity (Bardenhagen)'],
            'bardenhagen_grouping_policy': ['Per-Object Independent', 'By Material Node'],
            'velocity_group': ['Independent (Auto)', 'Bonded Group A', 'Bonded Group B', 'Bonded Group C', 'Bonded Group D', 'Bonded Group E', 'Bonded Group F'],
            'coupler_mode': ['Bonded (Single-Velocity)', 'Independent (Bardenhagen)'],
            'coupler_group_tag': ['Bonded Group A', 'Bonded Group B', 'Bonded Group C', 'Bonded Group D', 'Bonded Group E', 'Bonded Group F'],
            'enable_impact_welding': node.type === 'SPHDomain3D' ? undefined as any : ['Disabled', 'Enabled'],
            'enable_crack_splitting': (node.type === 'Material') ? ['Default', 'Disabled', 'Enabled'] : ['Disabled', 'Enabled'],
            'enable_gas_splitting': (node.type === 'Material') ? ['Default', 'Enabled', 'Disabled'] : undefined as any,
            'mpm_formulation': (node.type === 'Material')
                ? ['Default', 'Updated Lagrangian (ULMPM)', 'Total Lagrangian (TLMPM)']
                : ['Updated Lagrangian (ULMPM)', 'Total Lagrangian (TLMPM)'],
            'enable_frictional_heating': node.type === 'SPHDomain3D' ? undefined as any : ['Disabled', 'Enabled'],
            'enable_thermal_conduction': node.type === 'SPHDomain3D' ? undefined as any : ['Disabled', 'Enabled'],
            'bardenhagen_initial_tie': ['Disabled', 'Enabled'],
            'enable_dem_contact': ['Disabled', 'Enabled'],
            'dem_contact_mode': ['Gas-Solid Only', 'Ballistic Impacts & Gas', 'All Dynamic Contacts'],
            'boundary_condition': ['Free', 'Fixed Base', 'Fixed Entire'],
            'shape_type': node.type === 'FEMObject3D' ? ['Box', 'Cylinder', 'Plate', 'STL', 'LS-DYNA File'] : ((node.type === 'MPMObject3D' || node.type === 'SPHObject3D') ? ['Box', 'Sphere', 'Cylinder', 'STL'] : ['Rectangle', 'Circle']),
            'anisotropy_axis': ['X', 'Y', 'Z', 'Custom'],
            'mesh_source': ['Box Generator', 'Cylinder Generator', 'Plate Generator', 'STL File', 'LS-DYNA Keyword File'],
            'element_topology': node.type === 'FEMDomain3D'
                ? ['Hex8', 'Hex8_SRI', 'Hex8_FullGauss8', 'Tet4', 'Tet4_ANP']
                : ['Inherit Domain', 'Hex8', 'Hex8_SRI', 'Hex8_FullGauss8', 'Tet4', 'Tet4_ANP'],
            'space_time_scheme': (node.type === 'MPMDomain2D' || node.type === 'MPMDomain3D') ? 
                ['Leapfrog', 'RK2'] : 
                ['MUSCL-Hancock (2nd-Order Space/Time)', 'ADER-2 (2nd-Order Space/Time)', 'ADER-3 (3rd-Order Space/Time)'],
            'undex_coupling_method': ['ZonalHybrid MPM FV FEM', 'Eulerian Multimaterial FSI', 'One-Way Acoustic Impedance', 'LocalCurvedDAA', 'HighFidelityCFD', 'ZonalHybrid_MPM_FV_FEM'],
            'seabed_mesh_type': ['Pure_FV', 'Hybrid_MPM_Crater_FEM_FarField', 'Full_Domain_MPM', 'Local_Crater_MPM', 'Pure_Hex8_FEM', 'Pure_MPM', 'Rigid Acoustic Boundary'],
            'water_discretization_mode': ['Pure_FV', 'LPTP_Phase_Tracking_Sleeve', 'Full_Column_LPTP_Cylinder'],
            'detonator_source': ['Connected Detonator Node', 'Internal Coordinates'],
            'font_size': ['8', '9', '10', '11', '12', '13', '14', '15', '16', '18', '20', '22'],
            'stream_layout': ['Live Page (In-Place)', 'Multi-Line Cards', 'Dual-Deck (Page + Log)', 'Columnar (Fixed-Width)', 'Ultra-Compact', 'Standard Log'],
            'filter_level': ['All', 'Metrics Only', 'Logs Only'],
            'timestamp_mode': ['None', 'Relative', 'Clock'],
            'source_mode': ['manual', 'external_file'],
            'external_file_format': ['Auto', 'CSV', 'Binary Float32', 'HDF5'],
            'tait_variant_str': ['Isentropic', 'CaloricGruneisen', 'ShockHugoniot'],
            'tait_variant': ['0: Isentropic (Cole 1948)', '1: Caloric Grüneisen (Near-Field)', '2: Shock Hugoniot Reference'],
            'fsi_algorithm': ['CutCellPenalty', 'ImmersedBoundary', 'DirectMassCoupled'],
            'stl_outside_domain': ['nan', 'zero', 'omit'],
            'x_axis_mode': ['radius', 'cell_id'],
            'downsample_stride': ['1', '2', '3', '4', '5', '8']
        };

        if (key === 'telemetry_channel') {
            const select = document.createElement('select');
            select.className = 'property-input';
            select.dataset.paramKey = key;
            select.id = `param-input-${node.id}-${key}`;
            const opts = node.type === 'TelemetryContour'
                ? [
                    { v: 0, l: '0: Pressure P (Pa)' },
                    { v: 10, l: '10: Overpressure ΔP (Pa)' },
                    { v: 1, l: '1: Density ρ (kg/m³)' },
                    { v: 9, l: '9: Velocity Mag |u| (m/s)' },
                    { v: 2, l: '2: Radial Vel u_r (m/s)' },
                    { v: 3, l: '3: Axial Vel u_z (m/s)' },
                    { v: 4, l: '4: Specific Energy e (J/kg)' },
                    { v: 5, l: '5: Reacted Products α₁' },
                    { v: 6, l: '6: Unreacted Solid α₂' },
                    { v: 7, l: '7: MPM von Mises (Pa)' },
                    { v: 8, l: '8: MPM Plastic Strain ε_p' }
                ]
                : (node.type === 'VirtualGauges' || node.type === 'VirtualGauges3D')
                ? [
                    { v: 0, l: '0: Pressure P(t) [Pa]' },
                    { v: 7, l: '7: Overpressure ΔP(t) [Pa]' },
                    { v: 8, l: '8: Impulse I(t) [Pa·s]' },
                    { v: 1, l: '1: Density ρ(t) [kg/m³]' },
                    { v: 2, l: '2: Velocity |u|(t) [m/s]' },
                    { v: 3, l: '3: Internal Energy e(t) [J/kg]' },
                    { v: 4, l: '4: Reacted α₁(t)' },
                    { v: 5, l: '5: Unreacted α₂(t)' },
                    { v: 6, l: '6: Ambient Air(t)' }
                ]
                : [
                    { v: 0, l: '0: Pressure P(r) [Pa]' },
                    { v: 8, l: '8: Overpressure ΔP(r) [Pa]' },
                    { v: 1, l: '1: Density ρ(r) [kg/m³]' },
                    { v: 2, l: '2: Radial Velocity u_r(r) [m/s]' },
                    { v: 3, l: '3: Internal Energy e(r) [J/kg]' },
                    { v: 4, l: '4: All Species (α₁, α₂, Air)' },
                    { v: 5, l: '5: Reacted α₁(r)' },
                    { v: 6, l: '6: Unreacted α₂(r)' },
                    { v: 7, l: '7: Ambient Air(r)' }
                ];
            const curNum = Number(value ?? 0);
            opts.forEach(item => {
                const o = document.createElement('option');
                o.value = String(item.v);
                o.textContent = item.l;
                if (item.v === curNum) o.selected = true;
                select.appendChild(o);
            });
            select.addEventListener('change', () => {
                this.updateNodeParam(node, key, Number(select.value));
            });
            return select;
        }

        if (key === 'preset' && node.type === 'Material') {
            const groups = getCategorizedPresetsForModel(currentMatModel);
            const diff = getMaterialPresetDiff(node.parameters);
            const modBase = (diff.isModified && diff.basePreset) ? diff.basePreset : null;
            const select = this.createCategorizedDropdown(groups, String(value ?? ''), (val) => {
                if (val === '__modified__') return;
                this.updateNodeParam(node, key, val);
            }, modBase);
            select.dataset.paramKey = 'preset';

            if (diff.basePreset) {
                const wrap = document.createElement('div');
                wrap.style.display = 'flex';
                wrap.style.alignItems = 'center';
                wrap.style.gap = '4px';
                wrap.style.width = '100%';
                select.style.flex = '1';
                select.style.minWidth = '0';
                wrap.appendChild(select);

                const detachBtn = document.createElement('button');
                detachBtn.type = 'button';
                detachBtn.className = 'property-detach-btn';
                detachBtn.textContent = 'Make Custom';
                detachBtn.title = `Disconnect from "${diff.basePreset}" origin and convert to standalone Custom material (keeps all current values)`;
                detachBtn.addEventListener('click', (e) => {
                    e.stopPropagation();
                    e.preventDefault();
                    this.updateNodeParam(node, 'preset', 'Custom');
                    this.render(true);
                });
                wrap.appendChild(detachBtn);
                return wrap;
            }
            return select;
        }

        const allowedOptions = dropdowns[key] || PARAMETER_DEFINITIONS[key]?.allowedValues;
        if (allowedOptions && allowedOptions.length > 0) {
            const options = [...allowedOptions];
            let currentStr = String(value ?? '');
            if (options.includes('Enabled') && options.includes('Disabled')) {
                if (value === true || currentStr === 'true' || currentStr === 'Enabled') currentStr = 'Enabled';
                else if (value === false || currentStr === 'false' || currentStr === 'Disabled') currentStr = 'Disabled';
            }
            if (key === 'space_time_scheme' && (node.type === 'CFDSolver' || node.type === 'CFDSolver2D' || node.type === 'CFDSolver3D') && !currentStr) {
                const so = Number(node.parameters['spatial_order'] ?? 2);
                const to = Number(node.parameters['temporal_order'] ?? 4);
                if (so === 2 && (to === 5 || to === 2)) currentStr = 'ADER-2 (2nd-Order Space/Time)';
                else if (so === 3 && (to === 6 || to === 3)) currentStr = 'ADER-3 (3rd-Order Space/Time)';
                else currentStr = 'MUSCL-Hancock (2nd-Order Space/Time)';
            }
            return this.createDropdown(options, currentStr, (val) => {
                let castVal: any = val;
                if (val === 'Enabled') castVal = true;
                else if (val === 'Disabled') castVal = false;
                else if (NUMERIC_KEYS.has(key)) {
                    const num = Number(val);
                    if (!isNaN(num)) castVal = num;
                }
                this.updateNodeParam(node, key, castVal);
            });
        }

        if (typeof value === 'boolean' || ['auto_scale', 'log_scale', 'show_grid', 'show_gridlines', 'show_colorbar', 'interpolate', 'afterburn_enabled'].includes(key)) {
            return this.createCheckbox(Boolean(value), (v) => this.updateNodeParam(node, key, v));
        }

        if (typeof value === 'number' || NUMERIC_KEYS.has(key)) {
            const INTEGER_PARAM_KEYS = new Set([
                'nx', 'ny', 'nz', 'nr', 'num_cells', 'num_steps', 'num_substeps',
                'ppc', 'nearfield_ppc', 'charge_ppc', 'amr_tile_size', 'plot_stride',
                'max_steps', 'max_iterations', 'submesh_ratio', 'compression_level',
                'spatial_order', 'temporal_order', 'threads', 'num_threads', 'burn_zone_cells',
                'weibull_seed', 'random_seed'
            ]);
            const isInt = INTEGER_PARAM_KEYS.has(key) || key.startsWith('num_') || key.endsWith('_order') || key.endsWith('_threads');
            const input = document.createElement('input');
            input.type = 'number';
            input.className = 'property-input number-input';
            input.value = String(value ?? 0);
            input.step = isInt ? '1' : 'any';
            input.dataset.paramKey = key;
            input.id = `param-input-${node.id}-${key}`;
            input.addEventListener('focus', () => input.select());
            const commit = () => {
                const parsed = isInt ? parseInt(input.value, 10) : parseFloat(input.value);
                if (!isNaN(parsed)) {
                    this.updateNodeParam(node, key, parsed);
                }
            };
            input.addEventListener('input', commit);
            input.addEventListener('change', commit);
            input.addEventListener('blur', commit);

            if (key === 'ppc') {
                const isMpmObj = isParticleObject3DNode(node.type) || node.type === 'MPMObject2D';
                const curState = this.stateManager.getCurrentState();
                const ppcDomLabel = resolveParticleSolverMode(curState?.nodes, node, curState?.connections) === 'sph' ? 'γ-SPH' : 'MPM';
                input.min = isMpmObj ? '0' : '1';
                input.step = '1';
                input.title = isMpmObj ? `0 = Default (Inherit ${ppcDomLabel} Domain PPC); >= 1 overrides Domain PPC` : '';
                const wrapper = document.createElement('div');
                wrapper.style.display = 'flex';
                wrapper.style.flexDirection = 'column';
                wrapper.style.gap = '4px';
                wrapper.style.width = '100%';
                wrapper.appendChild(input);

                const chipRow = document.createElement('div');
                chipRow.style.display = 'flex';
                chipRow.style.gap = '4px';
                chipRow.style.flexWrap = 'wrap';
                const is2D = node.type.includes('2D');
                const presets: number[] = isMpmObj
                    ? (is2D ? [0, 1, 4, 9, 16] : [0, 1, 8, 27, 64])
                    : (is2D ? [1, 4, 9, 16] : [1, 8, 27, 64]);
                presets.forEach(preset => {
                    const btn = document.createElement('button');
                    btn.type = 'button';
                    btn.textContent = preset === 0 ? 'Default' : `${preset}`;
                    btn.title = preset === 0
                        ? `Inherit ${ppcDomLabel} Domain PPC (0)`
                        : (is2D
                            ? `${preset} pts/cell (${Math.round(Math.sqrt(preset))}×${Math.round(Math.sqrt(preset))})`
                            : `${preset} pts/cell (${Math.round(Math.cbrt(preset))}×${Math.round(Math.cbrt(preset))}×${Math.round(Math.cbrt(preset))})`);
                    btn.style.padding = '2px 6px';
                    btn.style.fontSize = '10px';
                    btn.style.fontWeight = '600';
                    btn.style.background = '#2a2d2e';
                    btn.style.color = preset === 0 ? '#c084fc' : '#94a3b8';
                    btn.style.border = '1px solid #444';
                    btn.style.borderRadius = '3px';
                    btn.style.cursor = 'pointer';
                    btn.addEventListener('click', (e) => {
                        e.preventDefault();
                        e.stopPropagation();
                        input.value = String(preset);
                        this.updateNodeParam(node, key, preset);
                    });
                    chipRow.appendChild(btn);
                });
                wrapper.appendChild(chipRow);
                return wrapper;
            }

            if (key === 'scale_x' && (node.type === 'STLGeometry' || (node.type === 'MPMObject3D' && node.parameters?.shape_type === 'STL'))) {
                const wrapper = document.createElement('div');
                wrapper.style.display = 'flex';
                wrapper.style.flexDirection = 'column';
                wrapper.style.gap = '4px';
                wrapper.style.width = '100%';
                wrapper.appendChild(input);

                const presetRow = document.createElement('div');
                presetRow.style.display = 'flex';
                presetRow.style.gap = '4px';
                presetRow.style.flexWrap = 'wrap';
                presetRow.style.marginTop = '2px';

                const presets = [
                    { label: 'mm → m', scale: 0.001 },
                    { label: 'cm → m', scale: 0.01 },
                    { label: 'in → m', scale: 0.0254 },
                    { label: '1:1 (m)', scale: 1.0 }
                ];

                presets.forEach(p => {
                    const btn = document.createElement('button');
                    btn.type = 'button';
                    btn.textContent = p.label;
                    btn.title = `Scale XYZ uniformly by ${p.scale}`;
                    btn.style.padding = '2px 5px';
                    btn.style.fontSize = '10px';
                    btn.style.background = '#2a2d2e';
                    btn.style.color = '#38bdf8';
                    btn.style.border = '1px solid #444';
                    btn.style.borderRadius = '3px';
                    btn.style.cursor = 'pointer';
                    btn.onclick = (e) => {
                        e.stopPropagation();
                        e.preventDefault();
                        this.updateNodeParam(node, 'scale_x', p.scale);
                        this.updateNodeParam(node, 'scale_y', p.scale);
                        this.updateNodeParam(node, 'scale_z', p.scale);
                        this.render(true);
                    };
                    presetRow.appendChild(btn);
                });
                wrapper.appendChild(presetRow);
                return wrapper;
            }

            return input;
        }

        // File & Directory path inputs with host file browser dialog
        const isFileOrDir = key === 'stl_file' || key === 'k_file' || key === 'output_dir' || key === 'vtk_dir' || key === 'external_file_path' || key === 'file_path';
        if (isFileOrDir) {
            return this.createFileInputWidget(node, key, value);
        }

        // Generic text input
        const textInput = document.createElement('input');
        textInput.type = 'text';
        textInput.className = 'property-input text-input';
        textInput.value = String(value ?? '');
        textInput.dataset.paramKey = key;
        textInput.id = `param-input-${node.id}-${key}`;
        textInput.addEventListener('focus', () => textInput.select());
        const commitText = () => {
            this.updateNodeParam(node, key, textInput.value);
        };
        textInput.addEventListener('input', commitText);
        textInput.addEventListener('change', commitText);
        textInput.addEventListener('blur', commitText);
        return textInput;
    }

    private createFileInputWidget(node: Node, key: string, value: any): HTMLElement {
        const wrapper = document.createElement('div');
        wrapper.className = 'property-file-input-wrapper';
        wrapper.style.display = 'flex';
        wrapper.style.alignItems = 'center';
        wrapper.style.gap = '4px';
        wrapper.style.width = '100%';

        const textInput = document.createElement('input');
        textInput.type = 'text';
        textInput.className = 'property-input text-input';
        textInput.value = String(value ?? '');
        textInput.dataset.paramKey = key;
        textInput.style.flex = '1';
        textInput.style.minWidth = '0';
        textInput.id = `param-input-${node.id}-${key}`;
        textInput.addEventListener('focus', () => textInput.select());

        const isStl = key === 'stl_file';
        const isK = key === 'k_file';
        const isDir = key === 'output_dir' || key === 'vtk_dir';
        const isExternal = key === 'external_file_path' || key === 'file_path';

        const commitText = () => {
            const val = textInput.value;
            this.updateNodeParam(node, key, val);
            if (val && val.includes('/')) {
                recordRecentFolder(val, isDir);
            }
            if (isStl) {
                const rand = Math.floor(Math.random() * 1000000);
                const simpleHash = 'stl_' + rand.toString(36);
                this.updateNodeParam(node, 'geometry_hash', simpleHash);
                (this.stateManager as any).invalidateSTLGeometry?.(node.id);
                const net = (window as any).networkManager;
                if (net && net.isConnected()) {
                    const activeWs = this.stateManager.getActiveWorkspace();
                    const modelId = activeWs?.activeModelId || 'default';
                    const activeModel = this.stateManager.getAllModels().find(m => m.id === modelId);
                    const resolvedPath = resolveResourcePath(val, activeModel?.filename);
                    net.send({ command: "LOAD_STL_GEOMETRY", filePath: resolvedPath, modelId });
                }
            } else if (isK) {
                const rand = Math.floor(Math.random() * 1000000);
                const simpleHash = 'k_' + rand.toString(36);
                this.updateNodeParam(node, 'geometry_hash', simpleHash);
            }
            this.updateLiveStats(node);
        };

        textInput.addEventListener('input', () => {
            this.updateNodeParam(node, key, textInput.value);
        });
        textInput.addEventListener('change', commitText);
        textInput.addEventListener('blur', commitText);
        textInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                commitText();
                textInput.blur();
            }
        });

        const applySelectedPath = (selectedPath: string) => {
            recordRecentFolder(selectedPath, isDir);
            textInput.value = selectedPath;
            this.updateNodeParam(node, key, selectedPath);
            if (isStl) {
                const rand = Math.floor(Math.random() * 1000000);
                const simpleHash = 'stl_' + rand.toString(36);
                this.updateNodeParam(node, 'geometry_hash', simpleHash);
                (this.stateManager as any).invalidateSTLGeometry?.(node.id);
                const net = (window as any).networkManager;
                if (net && net.isConnected()) {
                    const activeWs = this.stateManager.getActiveWorkspace();
                    const modelId = activeWs?.activeModelId || 'default';
                    const activeModel = this.stateManager.getAllModels().find(m => m.id === modelId);
                    const resolvedPath = resolveResourcePath(selectedPath, activeModel?.filename);
                    net.send({ command: "LOAD_STL_GEOMETRY", filePath: resolvedPath, modelId });
                }
            } else if (isK) {
                const rand = Math.floor(Math.random() * 1000000);
                const simpleHash = 'k_' + rand.toString(36);
                this.updateNodeParam(node, 'geometry_hash', simpleHash);
            }
            this.render(true);
        };

        const openBrowser = (initialFolderOverride?: string) => {
            const activeWs = this.stateManager.getActiveWorkspace();
            const activeModel = this.stateManager.getAllModels().find(m => m.id === activeWs?.activeModelId);
            const rawVal = String(node.parameters[key] || '').trim();
            const startPath = initialFolderOverride
                || (rawVal && rawVal !== 'None specified' ? resolveResourcePath(rawVal, activeModel?.filename) : (activeModel?.filename || ''));

            let title = 'Select File (Host)';
            let mode: 'open' | 'save' = 'open';
            let selectFolderOnly = false;
            let filters: FileFilterPreset[] | undefined = undefined;

            if (isStl) {
                title = 'Select STL 3D Geometry (*.stl)';
                mode = 'open';
                filters = [
                    { label: 'STL 3D Geometry (*.stl)', extensions: ['.stl'] },
                    { label: 'All Files (*.*)', extensions: ['*'] }
                ];
            } else if (isK) {
                title = 'Select LS-DYNA Keyword File (*.k, *.key)';
                mode = 'open';
                filters = [
                    { label: 'LS-DYNA Keyword Files (*.k, *.key, *.dyn)', extensions: ['.k', '.key', '.dyn'] },
                    { label: 'All Files (*.*)', extensions: ['*'] }
                ];
            } else if (isDir) {
                title = 'Select Output Directory (Host)';
                mode = 'save';
                selectFolderOnly = true;
            } else if (isExternal) {
                title = 'Select Data/Sensor File (Host)';
                mode = 'open';
                filters = [
                    { label: 'Data / CSV Files (*.dat, *.csv, *.txt, *.json)', extensions: ['.dat', '.csv', '.txt', '.json'] },
                    { label: 'All Files (*.*)', extensions: ['*'] }
                ];
            }

            const browser = new HostFileBrowserModal(
                (window as any).networkManager,
                {
                    title,
                    mode,
                    selectFolderOnly,
                    initialPath: startPath,
                    filters,
                    onSelect: applySelectedPath
                }
            );
            browser.open(startPath);
        };

        const browseBtn = document.createElement('button');
        browseBtn.type = 'button';
        browseBtn.className = 'property-file-browse-btn';
        browseBtn.title = isDir ? 'Browse directory on host filesystem...' : 'Browse file on host filesystem...';
        browseBtn.textContent = 'Browse';
        browseBtn.style.padding = '2px 8px';
        browseBtn.style.fontSize = '10px';
        browseBtn.style.fontWeight = '500';
        browseBtn.style.background = '#272a34';
        browseBtn.style.color = '#38bdf8';
        browseBtn.style.border = '1px solid #3b4252';
        browseBtn.style.borderRadius = '3px';
        browseBtn.style.cursor = 'pointer';
        browseBtn.style.whiteSpace = 'nowrap';
        browseBtn.style.flexShrink = '0';
        browseBtn.style.transition = 'all 0.15s ease';

        browseBtn.onmouseenter = () => {
            browseBtn.style.background = '#38bdf8';
            browseBtn.style.color = '#0f172a';
            browseBtn.style.borderColor = '#38bdf8';
        };
        browseBtn.onmouseleave = () => {
            browseBtn.style.background = '#272a34';
            browseBtn.style.color = '#38bdf8';
            browseBtn.style.borderColor = '#3b4252';
        };

        browseBtn.onclick = (e) => {
            e.preventDefault();
            e.stopPropagation();
            openBrowser();
        };

        const recentBtn = document.createElement('button');
        recentBtn.type = 'button';
        recentBtn.className = 'property-file-browse-btn';
        recentBtn.title = isDir
            ? 'Set directory from Recent Folders'
            : 'Open file browser directly in a Recent Folder';
        recentBtn.textContent = '🕒';
        recentBtn.style.padding = '2px 5px';
        recentBtn.style.fontSize = '10px';
        recentBtn.style.background = '#272a34';
        recentBtn.style.color = '#94a3b8';
        recentBtn.style.border = '1px solid #3b4252';
        recentBtn.style.borderRadius = '3px';
        recentBtn.style.cursor = 'pointer';
        recentBtn.style.flexShrink = '0';
        recentBtn.onclick = (e) => {
            e.preventDefault();
            e.stopPropagation();
            showRecentFoldersQuickMenu(
                recentBtn,
                (folderPath) => {
                    if (isDir) {
                        applySelectedPath(folderPath);
                    } else {
                        openBrowser(folderPath);
                    }
                },
                {
                    title: isDir ? `Set ${key}` : `Browse ${key} from Recent Folder`,
                    onBrowse: () => openBrowser()
                }
            );
        };

        wrapper.appendChild(textInput);
        wrapper.appendChild(browseBtn);
        wrapper.appendChild(recentBtn);
        return wrapper;
    }

    private createCategorizedDropdown(
        groups: { category: string; presets: string[] }[],
        selected: string,
        onChange: (val: string) => void,
        modifiedFromPreset?: string | null
    ): HTMLSelectElement {
        const select = document.createElement('select');
        select.className = 'property-select';
        const selectedStr = String(selected ?? '').trim();
        const normalize = (s: any) => String(s ?? '').toLowerCase().replace(/[\s_\-]/g, '');
        const normSelected = normalize(selectedStr);

        let matchFound = false;
        if (modifiedFromPreset) {
            const modEl = document.createElement('option');
            modEl.value = '__modified__';
            modEl.textContent = `Modified: ${modifiedFromPreset}`;
            modEl.selected = true;
            modEl.disabled = true;
            select.appendChild(modEl);
            matchFound = true;
        }

        groups.forEach(g => {
            const optgroup = document.createElement('optgroup');
            optgroup.label = g.category;
            g.presets.forEach(opt => {
                const el = document.createElement('option');
                el.value = opt;
                el.textContent = opt;
                const isMatch = !modifiedFromPreset && (
                    opt === selectedStr ||
                    opt.toLowerCase() === selectedStr.toLowerCase() ||
                    (normSelected !== '' && normalize(opt) === normSelected)
                );
                if (isMatch && !matchFound) {
                    el.selected = true;
                    matchFound = true;
                }
                optgroup.appendChild(el);
            });
            select.appendChild(optgroup);
        });

        // Always guarantee the selector is populated with current value if unmatched
        if (!matchFound && selectedStr !== '') {
            const customEl = document.createElement('option');
            customEl.value = selectedStr;
            customEl.textContent = `${selectedStr} (Custom)`;
            customEl.selected = true;
            select.appendChild(customEl);
            matchFound = true;
        }

        // Guarantee select is never empty
        if (select.options.length === 0) {
            const noneEl = document.createElement('option');
            noneEl.value = '';
            noneEl.textContent = '(None / Disconnected)';
            noneEl.selected = true;
            select.appendChild(noneEl);
        } else if (!matchFound) {
            select.selectedIndex = 0;
        }

        select.addEventListener('change', () => onChange(select.value));
        return select;
    }

    private createDropdown(options: Array<string | { value: string; label: string }>, selected: string, onChange: (val: string) => void, paramKey?: string): HTMLSelectElement {
        const select = document.createElement('select');
        select.className = 'property-select';
        if (paramKey) select.dataset.paramKey = paramKey;
        const selectedStr = String(selected ?? '').trim();
        const normalize = (s: any) => String(s ?? '').toLowerCase().replace(/[\s_\-]/g, '');
        const normSelected = normalize(selectedStr);

        let matchFound = false;
        options.forEach(opt => {
            const el = document.createElement('option');
            const val = typeof opt === 'string' ? opt : opt.value;
            const text = typeof opt === 'string' ? opt : opt.label;
            el.value = val;
            el.textContent = text;
            el.style.backgroundColor = '#141822';
            el.style.color = '#e2e8f0';

            const isMatch = (
                val === selectedStr ||
                val.toLowerCase() === selectedStr.toLowerCase() ||
                (normSelected !== '' && normalize(val) === normSelected)
            );

            if (isMatch && !matchFound) {
                el.selected = true;
                matchFound = true;
            }
            select.appendChild(el);
        });

        // Always guarantee the selector is populated with current value if unmatched
        if (!matchFound && selectedStr !== '') {
            const customEl = document.createElement('option');
            customEl.value = selectedStr;
            customEl.textContent = selectedStr;
            customEl.selected = true;
            customEl.style.backgroundColor = '#141822';
            customEl.style.color = '#e2e8f0';
            select.appendChild(customEl);
            matchFound = true;
        }

        // Guarantee select is never empty
        if (select.options.length === 0) {
            const noneEl = document.createElement('option');
            noneEl.value = '';
            noneEl.textContent = '(None / Disconnected)';
            noneEl.selected = true;
            select.appendChild(noneEl);
        } else if (!matchFound) {
            select.selectedIndex = 0;
        }

        select.addEventListener('change', () => onChange(select.value));
        return select;
    }

    private createNumberInput(val: number, onChange: (val: number) => void, paramKey?: string): HTMLInputElement {
        const input = document.createElement('input');
        input.type = 'number';
        input.className = 'property-input number-input';
        input.value = String(val);
        if (paramKey) input.dataset.paramKey = paramKey;
        input.addEventListener('focus', () => input.select());
        const commit = () => {
            const parsed = parseFloat(input.value);
            if (!isNaN(parsed)) {
                onChange(parsed);
            }
        };
        input.addEventListener('input', commit);
        input.addEventListener('change', commit);
        input.addEventListener('blur', commit);
        return input;
    }

    private createCoordInput(val: number, onChange: (val: number) => void, paramKey?: string): HTMLInputElement {
        const input = document.createElement('input');
        input.type = 'number';
        input.step = 'any';
        input.className = 'property-input number-input';
        input.value = Number(val).toString();
        input.style.fontFamily = "'JetBrains Mono', monospace";
        input.style.fontSize = '11px';
        input.style.width = '100%';
        input.style.boxSizing = 'border-box';
        if (paramKey) input.dataset.paramKey = paramKey;
        input.addEventListener('focus', () => input.select());
        const commit = () => {
            const parsed = parseFloat(input.value);
            if (!isNaN(parsed) && parsed !== val) {
                onChange(parsed);
            }
        };
        input.addEventListener('change', commit);
        input.addEventListener('blur', commit);
        input.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                input.blur();
            }
        });
        return input;
    }

    private createPrecisionFloatInput(
        val: number,
        min: number = -2.0,
        max: number = 2.0,
        step: number = 0.001,
        onChange: (val: number) => void,
        paramKey?: string
    ): HTMLElement {
        const wrapper = document.createElement('div');
        wrapper.className = 'property-float-input-box';
        wrapper.style.display = 'flex';
        wrapper.style.alignItems = 'center';
        wrapper.style.gap = '6px';
        wrapper.style.width = '100%';
        if (paramKey) wrapper.dataset.paramKey = paramKey;

        const slider = document.createElement('input');
        slider.type = 'range';
        slider.min = String(min);
        slider.max = String(max);
        slider.step = String(step);
        slider.value = String(val);
        slider.className = 'property-slider';
        slider.style.flex = '1';
        if (paramKey) slider.dataset.paramKey = paramKey;

        const numInput = document.createElement('input');
        numInput.type = 'number';
        numInput.step = 'any';
        numInput.min = String(min);
        numInput.max = String(max);
        numInput.value = Number(val).toString();
        numInput.className = 'property-input number-input';
        numInput.style.width = '75px';
        numInput.style.fontFamily = "'JetBrains Mono', monospace";
        numInput.style.fontSize = '11px';
        if (paramKey) numInput.dataset.paramKey = paramKey;
        numInput.addEventListener('focus', () => numInput.select());

        const decimals = step < 0.0001 ? 5 : (step < 0.001 ? 4 : (step < 0.01 ? 3 : 2));

        slider.addEventListener('input', () => {
            const parsed = parseFloat(slider.value);
            numInput.value = parsed.toFixed(decimals);
            onChange(parsed);
        });

        const commitNumber = () => {
            const parsed = parseFloat(numInput.value);
            if (!isNaN(parsed)) {
                slider.value = String(parsed);
                onChange(parsed);
            }
        };
        numInput.addEventListener('input', commitNumber);
        numInput.addEventListener('change', commitNumber);
        numInput.addEventListener('blur', commitNumber);

        wrapper.appendChild(slider);
        wrapper.appendChild(numInput);
        return wrapper;
    }

    private createCheckbox(checked: boolean, onChange: (val: boolean) => void, paramKey?: string): HTMLElement {
        const wrapper = document.createElement('label');
        wrapper.className = 'property-checkbox-label';
        const cb = document.createElement('input');
        cb.type = 'checkbox';
        cb.checked = checked;
        cb.className = 'property-checkbox';
        if (paramKey) cb.dataset.paramKey = paramKey;
        cb.addEventListener('change', () => onChange(cb.checked));
        wrapper.appendChild(cb);
        return wrapper;
    }

    private createSlider(min: number, max: number, step: number, val: number, onChange: (val: number) => void, paramKey?: string): HTMLElement {
        const box = document.createElement('div');
        box.className = 'property-slider-box';
        if (paramKey) box.dataset.paramKey = paramKey;
        const slider = document.createElement('input');
        slider.type = 'range';
        slider.min = String(min);
        slider.max = String(max);
        slider.step = String(step);
        slider.value = String(val);
        slider.className = 'property-slider';
        if (paramKey) slider.dataset.paramKey = paramKey;

        const label = document.createElement('span');
        label.className = 'property-slider-val';
        label.textContent = val.toFixed(2);

        slider.addEventListener('input', () => {
            const num = parseFloat(slider.value);
            label.textContent = num.toFixed(2);
            onChange(num);
        });

        box.appendChild(slider);
        box.appendChild(label);
        return box;
    }

    private createColorPicker(color: string, onChange: (hex: string) => void): HTMLElement {
        const wrapper = document.createElement('div');
        wrapper.style.display = 'flex';
        wrapper.style.alignItems = 'center';
        wrapper.style.gap = '8px';

        const input = document.createElement('input');
        input.type = 'color';
        input.value = color && color.startsWith('#') ? color : '#ff3d00';
        input.style.width = '32px';
        input.style.height = '24px';
        input.style.padding = '0';
        input.style.border = '1px solid #334155';
        input.style.borderRadius = '3px';
        input.style.cursor = 'pointer';
        input.style.backgroundColor = 'transparent';

        const textInput = document.createElement('input');
        textInput.type = 'text';
        textInput.value = input.value;
        textInput.className = 'property-input';
        textInput.style.width = '75px';
        textInput.style.fontFamily = "'JetBrains Mono', monospace";
        textInput.style.fontSize = '11px';
        textInput.addEventListener('focus', () => textInput.select());

        input.addEventListener('input', () => {
            textInput.value = input.value;
            onChange(input.value);
        });

        textInput.addEventListener('change', () => {
            if (/^#[0-9A-Fa-f]{6}$/.test(textInput.value)) {
                input.value = textInput.value;
                onChange(textInput.value);
            }
        });

        wrapper.appendChild(input);
        wrapper.appendChild(textInput);
        return wrapper;
    }

    private buildAccordion(groupId: string, title: string, count?: number): { accordion: HTMLElement; content: HTMLElement | null } {
        const accordion = document.createElement('div');
        const isCollapsed = this.collapsedAccordions.has(groupId);
        accordion.className = `property-accordion ${isCollapsed ? 'collapsed' : 'open'}`;

        const header = document.createElement('div');
        header.className = 'accordion-header';
        const countHtml = count !== undefined ? `<span class="accordion-count">(${count})</span>` : '';
        header.innerHTML = `
            <span class="accordion-caret">${isCollapsed ? '▶' : '▼'}</span>
            <span class="accordion-title">${title}</span>
            ${countHtml}
        `;
        header.addEventListener('click', () => {
            if (this.collapsedAccordions.has(groupId)) {
                this.collapsedAccordions.delete(groupId);
            } else {
                this.collapsedAccordions.add(groupId);
            }
            this.render(true);
        });

        accordion.appendChild(header);

        if (!isCollapsed) {
            const content = document.createElement('div');
            content.className = 'accordion-content';
            accordion.appendChild(content);
            return { accordion, content };
        }
        return { accordion, content: null };
    }

    private getActiveViewportNode(node?: Node): Node | null {
        if (node?.type === 'Telemetry3DViewport') return node;
        const owningModel = node ? (this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel()) : this.stateManager.getActiveModel();
        if (owningModel) {
            let vp = owningModel.nodes.find((n: any) => n.type === 'Telemetry3DViewport');
            if (!vp) {
                const has3D = owningModel.nodes.some((n: any) => 
                    isDomainMesh3DNode(n.type) || n.type === 'CFDSolver3D' || 
                    n.type === 'MPMDomain3D' || n.type === 'MPMObject3D' || 
                    n.type === 'FEMDomain3D' || n.type === 'FEMObject3D' || 
                    n.type === 'STLGeometry'
                );
                if (has3D) {
                    this.stateManager.healModelGraph(owningModel);
                    vp = owningModel.nodes.find((n: any) => n.type === 'Telemetry3DViewport');
                }
            }
            if (vp) return vp;
        }
        const focusedId = this.stateManager.getFocusedViewportId();
        if (focusedId) {
            for (const m of this.stateManager.getAllModels()) {
                const found = m.nodes.find(n => n.id === focusedId || n.id === `virtual-viewport-${focusedId}`);
                if (found) return found;
            }
        }
        if (!owningModel) {
            return this.stateManager.getAllModels().flatMap(m => m.nodes).find(n => n.type === 'Telemetry3DViewport') || null;
        }
        return null;
    }

    private getSelectedNode(): Node | null {
        if (!this.currentNodeId) return null;
        const state = this.stateManager.getCurrentState();
        let node = state?.nodes.find(n => n.id === this.currentNodeId);
        if (!node) {
            for (const m of this.stateManager.getAllModels()) {
                node = m.nodes.find(n => n.id === this.currentNodeId);
                if (node) break;
            }
        }
        return node || null;
    }

    private updateDisplayParam(node: Node, key: string, value: any): void {
        // 1. Update parameter in-place on inspected node
        this.stateManager.updateNodeParametersInPlace(node.id, { [key]: value });

        // 2. Synchronize domain defaults to active viewport node if inspected node is a domain
        const isDomainNode = (node.type === 'MPMDomain3D' || node.type === 'SPHDomain3D' || node.type === 'MPMDomain2D' || node.type === 'FEMDomain3D');
        const vpNode = this.getActiveViewportNode(node);
        if (isDomainNode && vpNode && vpNode.id !== node.id) {
            const vpSharedKeys = new Set([
                'mpmParticleDiameter', 'mpmParticleSize', 'mpmParticleQuantity',
                'mpmParticleColormap', 'mpmParticleOpacity', 'mpmParticleAutoScale', 'mpmParticleLogScale',
                'mpmParticleMinVal', 'mpmParticleMaxVal', 'mpmParticleWireframe', 'mpmParticleRenderMode', 'mpmParticleShowColorbar',
                'mpmContourLevels', 'mpmSmoothContours',
                'femSolid', 'femWireframe', 'femResults', 'femQuantity',
                'femColormap', 'femOpacity', 'femLighting', 'femAutoScale', 'femLogScale',
                'femShowColorbar', 'femMinVal', 'femMaxVal', 'femContourLevels', 'femSmoothContours',
                'beamSolid', 'beamWireframe', 'rebarSolid', 'rebarWireframe',
                'beamOpacity', 'rebarOpacity', 'beamRadius', 'rebarRadius', 'beamQuantity', 'beamColormap',
                'beamAutoScale', 'beamLogScale', 'beamMinVal', 'beamMaxVal', 'beamContourLevels', 'beamSmoothContours'
            ]);
            if (vpSharedKeys.has(key)) {
                this.stateManager.updateNodeParametersInPlace(vpNode.id, { [key]: value });
            }
        }

        if (node.type === 'Telemetry3DViewport') {
            const vpToDomainKeys = new Set([
                'mpmParticleDiameter', 'mpmParticleSize', 'mpmParticleQuantity',
                'mpmParticleColormap', 'mpmParticleOpacity', 'mpmParticleAutoScale', 'mpmParticleLogScale',
                'mpmParticleMinVal', 'mpmParticleMaxVal', 'mpmParticleWireframe', 'mpmParticleRenderMode',
                'mpmParticleShowColorbar', 'mpmContourLevels', 'mpmSmoothContours'
            ]);
            if (vpToDomainKeys.has(key)) {
                const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
                if (owningModel) {
                    const mpmDomainNodes = owningModel.nodes.filter((n: any) => n.type === 'MPMDomain3D' || n.type === 'SPHDomain3D' || n.type === 'MPMDomain2D');
                    for (const mn of mpmDomainNodes) {
                        this.stateManager.updateNodeParametersInPlace(mn.id, { [key]: value });
                    }
                }
            }
        }

        // 3. Dispatch to layoutManager components
        const lm = (window as any).layoutManager;
        if (lm && lm.components) {
            lm.components.forEach((comp: any) => {
                const inst = comp.instance;
                if (!inst) return;
                const layerMap: Record<string, string> = {
                    show_slices: 'slices',
                    showMPMParticles: 'mpm',
                    showFEMMesh: 'fem',
                    showBeams: 'beams',
                    showRebar: 'rebar',
                    show_stl: 'stl',
                    show_obstacles: 'obstacles',
                    show_charge: 'charge',
                    show_detonators: 'detonator',
                    show_detonator: 'detonator',
                    show_triggers: 'detonator',
                    show_trigger: 'detonator',
                    show_grid: 'grid',
                    show_grid_box: 'gridBox',
                    show_gauges: 'gauges',
                    lightingEnabled: 'lighting'
                };
                if (node.type === 'Telemetry3DViewport' && layerMap[key] && inst.setLayerVisibility) {
                    inst.setLayerVisibility(layerMap[key], Boolean(value));
                }
                const shadingKeys = new Set([
                    'lightingEnabled', 'aoEnabled', 'aoRadius', 'aoIntensity', 'aoSphereImpostor',
                    'mpmParticleDiameter', 'mpmParticleSize', 'mpmParticleRenderMode', 'mpmParticleWireframe',
                    'mpmParticleOpacity', 'mpmParticleQuantity', 'mpmParticleColormap', 'mpmParticleAutoScale',
                    'mpmParticleMinVal', 'mpmParticleMaxVal', 'mpmParticleLogScale', 'mpmParticleShowColorbar',
                    'mpmContourLevels', 'mpmSmoothContours',
                    'femSolid', 'femWireframe', 'femResults', 'femQuantity', 'femColormap', 'femOpacity',
                    'femLighting', 'femAutoScale', 'femLogScale', 'femShowColorbar', 'femMinVal', 'femMaxVal',
                    'femContourLevels', 'femSmoothContours',
                    'beamSolid', 'beamWireframe', 'beamOpacity', 'beamRadius', 'rebarSolid', 'rebarWireframe',
                    'rebarOpacity', 'rebarRadius', 'beamQuantity', 'beamColormap', 'beamAutoScale', 'beamLogScale',
                    'beamMinVal', 'beamMaxVal', 'beamContourLevels', 'beamSmoothContours',
                    'stl_solids', 'stl_wireframe', 'stl_lighting', 'stl_colormap', 'stl_opacity',
                    'stl_show_results', 'stl_quantity', 'stl_auto_scale', 'stl_log_scale', 'stl_show_colorbar',
                    'stl_min_val', 'stl_max_val',
                    'obstacles_solid', 'obstacles_gridlines', 'obstacles_lighting', 'obstacles_colormap',
                    'obstacles_opacity', 'obstacles_quantity', 'obstacles_auto_scale', 'obstacles_log_scale',
                    'obstacles_min_val', 'obstacles_max_val',
                    'charge_solid', 'charge_wireframe', 'charge_lighting', 'charge_opacity', 'charge_color', 'chargeColor',
                    'detonatorSolid', 'detonatorWireframe', 'detonatorLighting', 'detonatorSize', 'detonatorOpacity',
                    'triggerSolid', 'triggerWireframe', 'triggerLighting', 'triggerSize', 'triggerOpacity',
                    'gauge_solid', 'gauge_size', 'gauge_opacity', 'gauge_quantity',
                    'grid_opacity', 'grid_meshlines', 'cell_edges', 'sliceContourLevels', 'sliceSmoothContours'
                ]);
                if (shadingKeys.has(key)) {
                    if (inst.setShadingConfig) inst.setShadingConfig({ [key]: value });
                }
                const targetLayerMap: Record<string, string> = {
                    mpmParticleColormap: 'mpm',
                    mpmParticleQuantity: 'mpm',
                    femColormap: 'fem',
                    femQuantity: 'fem',
                    stl_colormap: 'stl',
                    stl_quantity: 'stl',
                    obstacles_colormap: 'obstacles',
                    obstacles_quantity: 'obstacles',
                    beamColormap: 'beams',
                    beamQuantity: 'beams',
                    colormap: 'slices',
                    quantity: 'slices'
                };
                const targetLayer = targetLayerMap[key];
                if (['colormap', 'mpmParticleColormap', 'femColormap', 'stl_colormap', 'obstacles_colormap', 'beamColormap'].includes(key)) {
                    if (inst.setColormap) inst.setColormap(value, undefined, undefined, targetLayer);
                }
                if (['quantity', 'mpmParticleQuantity', 'femQuantity', 'stl_quantity', 'obstacles_quantity', 'beamQuantity'].includes(key)) {
                    if (inst.setQuantity) inst.setQuantity(value, targetLayer);
                }
                if (key === 'slices' && inst.setSlices) {
                    inst.setSlices(value);
                }
                if ((key === 'refresh_rate' || key === 'viewport_refresh_rate') && inst.setRefreshRate) {
                    const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
                    inst.setRefreshRate(Number(value), owningModel?.id);
                }
            });
        }

        // 4. Dispatch to TransportController
        const tc = (window as any).transportController;
        if (tc) {
            tc.syncStateFromViewport?.();
            tc.requestTabRender?.();
        }
    }

    private updateNodeParam(node: Node, key: string, value: any): void {
        const updates: Record<string, any> = { [key]: value };

        if (node.type === 'Material' && key === 'preset') {
            if (value === 'Custom') {
                delete node.parameters['base_preset'];
                delete node.parameters['reference'];
                delete node.parameters['test_method'];
                updates['provenance'] = 'user';
            }
            const presetData = MPM_MATERIAL_PRESETS[value];
            if (presetData) {
                updates['base_preset'] = value;
                Object.assign(updates, presetData);
                if (presetData.category === 'Ideal Gas Presets') {
                    updates['material_type'] = 'Air';
                    updates['material_model'] = 'Ideal Gas';
                    const rSpec = presetData.ideal_R ?? 287.058;
                    updates['ideal_R'] = rSpec;
                    if (presetData.atm_pressure !== undefined) {
                        updates['ambient_p'] = presetData.atm_pressure;
                        const t = presetData.atm_temperature || 288.15;
                        const rho = presetData.density ?? (presetData.atm_pressure / (rSpec * t));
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
                } else if (presetData.category === 'Energetic Solids & Unreacted Explosives' ||
                           presetData.category === 'CREST Reactive Burn Presets') {
                    // Energetic solid presets must activate the CREST reactive burn model
                    // so the backend detonation hotspot logic is triggered on INIT_MPM_3D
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
            if (value === 'Ideal Gas') {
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
            } else if (value === 'Tait Water') {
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
            } else if (value === 'JWL Detonation Gas') {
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
            } else if (value === 'Ideal Gas Charge') {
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
            } else if (value === 'JWL Programmed Burn') {
                updates['material_model'] = 'JWL Programmed Burn';
                updates['material_type'] = 'JWL Charge';
                const defPreset = 'C-4 (Composition C-4) - JWL Programmed Burn';
                updates['preset'] = defPreset;
                const presetData = MPM_MATERIAL_PRESETS[defPreset];
                if (presetData) Object.assign(updates, presetData);
                updates['solid_model'] = presetData?.solid_model || 'Mie-Grüneisen Shock Reactant';
                updates['burn_model'] = presetData?.burn_model || 'Programmed Wavefront Burn';
                updates['product_model'] = presetData?.product_model || 'JWL Product Gas';
            } else if (value === 'Lee-Tarver Ignition & Growth') {
                updates['material_model'] = 'Lee-Tarver Ignition & Growth';
                updates['material_type'] = 'JWL Charge';
                const defPreset = getDefaultPresetForModel(value) || 'PBX 9501 (LLNL Ignition & Growth)';
                updates['preset'] = defPreset;
                const presetData = MPM_MATERIAL_PRESETS[defPreset];
                if (presetData) Object.assign(updates, presetData);
                updates['solid_model'] = presetData?.solid_model || 'Unreacted JWL (Lee-Tarver)';
                updates['burn_model'] = presetData?.burn_model || 'Lee-Tarver 3-Stage ODE';
                updates['product_model'] = presetData?.product_model || 'JWL Product Gas';
            } else if (value === 'CREST Reactive Burn') {
                updates['material_model'] = 'CREST Reactive Burn';
                updates['material_type'] = 'JWL Charge';
                const defPreset = getDefaultPresetForModel(value) || 'Custom';
                updates['preset'] = defPreset;
                const presetData = MPM_MATERIAL_PRESETS[defPreset];
                if (presetData) Object.assign(updates, presetData);
                updates['solid_model'] = presetData?.solid_model || 'Davis Solid Reactant';
                updates['burn_model'] = presetData?.burn_model || 'CREST Shock Entropy Kinetics';
                updates['product_model'] = presetData?.product_model || 'Davis Detonation Product';
            } else if (value === 'Davis Reactive Burn') {
                updates['material_model'] = 'Davis Reactive Burn';
                updates['material_type'] = 'JWL Charge';
                const defPreset = getDefaultPresetForModel(value) || 'Custom';
                updates['preset'] = defPreset;
                const presetData = MPM_MATERIAL_PRESETS[defPreset];
                if (presetData) Object.assign(updates, presetData);
                updates['solid_model'] = presetData?.solid_model || 'Davis Solid Reactant';
                updates['burn_model'] = presetData?.burn_model || 'Davis Single-Term Arrhenius Burn';
                updates['product_model'] = presetData?.product_model || 'Davis Detonation Product';
            } else {
                delete updates['material_type'];
                delete updates['composition'];
                delete updates['solid_model'];
                delete updates['burn_model'];
                delete updates['product_model'];
                const defPreset = getDefaultPresetForModel(value);
                if (defPreset) {
                    updates['preset'] = defPreset;
                    const presetData = MPM_MATERIAL_PRESETS[defPreset];
                    if (presetData) {
                        Object.assign(updates, presetData);
                    }
                }
            }
        } else if (node.type === 'Material' && (key === 'atm_pressure' || key === 'atm_temperature' || key === 'initial_temperature' || key === 'ideal_R' || key === 'gamma')) {
            const p = Number(key === 'atm_pressure' ? value : (node.parameters['atm_pressure'] ?? 101325.0));
            const t = Number((key === 'atm_temperature' || key === 'initial_temperature') ? value : (node.parameters['initial_temperature'] ?? node.parameters['atm_temperature'] ?? 288.15));
            const rSpec = Math.max(1.0, Number(key === 'ideal_R' ? value : (node.parameters['ideal_R'] ?? 287.058)));
            updates['initial_temperature'] = t;
            updates['atm_temperature'] = t;
            if (node.parameters['material_model'] === 'Ideal Gas' || node.parameters['material_type'] === 'Air') {
                if (key === 'gamma') updates['ideal_gamma'] = Number(value);
                const rho = p / (rSpec * Math.max(1.0, t));
                updates['density'] = rho;
                updates['ambient_rho'] = rho;
                updates['ambient_p'] = p;
            } else if (node.parameters['material_model'] === 'Ideal Gas Charge' || node.parameters['material_type'] === 'Ideal Gas Charge') {
                const gamma = Number(key === 'gamma' ? value : (node.parameters['ideal_gamma'] ?? 1.4));
                if (key === 'gamma') updates['ideal_gamma'] = gamma;
                const cv = rSpec / Math.max(0.01, gamma - 1.0);
                if (key === 'ideal_R') {
                    const e0 = Number(node.parameters['ideal_e_0'] ?? node.parameters['detonation_energy'] ?? 4.29e6);
                    updates['initial_temperature'] = e0 / cv;
                } else {
                    const e0 = cv * t;
                    updates['ideal_e_0'] = e0;
                    updates['detonation_energy'] = e0;
                }
            } else {
                updates['T_room'] = t;
                if (node.parameters['davis_t0'] !== undefined) updates['davis_t0'] = t;
            }
            updates['preset'] = 'Custom';
        } else if (node.type === 'Material' && (key === 'ideal_e_0' || key === 'detonation_energy') && (node.parameters['material_model'] === 'Ideal Gas Charge' || node.parameters['material_type'] === 'Ideal Gas Charge')) {
            const e0 = Number(value);
            const gamma = Number(node.parameters['ideal_gamma'] ?? node.parameters['gamma'] ?? 1.4);
            const rSpec = Math.max(1.0, Number(node.parameters['ideal_R'] ?? 287.058));
            const cv = rSpec / Math.max(0.01, gamma - 1.0);
            const t = e0 / cv;
            updates['ideal_e_0'] = e0;
            updates['detonation_energy'] = e0;
            updates['initial_temperature'] = t;
            updates['preset'] = 'Custom';
        } else if (node.type === 'Material' && (key === 'ideal_gamma' || key === 'gamma') && (node.parameters['material_model'] === 'Ideal Gas Charge' || node.parameters['material_type'] === 'Ideal Gas Charge')) {
            const gamma = Number(value);
            const rSpec = Math.max(1.0, Number(node.parameters['ideal_R'] ?? 287.058));
            const cv = rSpec / Math.max(0.01, gamma - 1.0);
            const e0 = Number(node.parameters['ideal_e_0'] ?? node.parameters['detonation_energy'] ?? 4.29e6);
            updates['ideal_gamma'] = gamma;
            updates['gamma'] = gamma;
            updates['initial_temperature'] = e0 / cv;
            updates['preset'] = 'Custom';
        } else if (node.type === 'Material' && key === 'density' && node.parameters['material_model'] === 'Ideal Gas') {
            updates['ambient_rho'] = Number(value);
            updates['preset'] = 'Custom';
        } else if (node.type === 'Material' && (key === 'solid_model' || key === 'burn_model' || key === 'product_model')) {
            updates['preset'] = 'Custom';
            updates['provenance'] = 'user';
            if (key === 'solid_model') {
                if (value === 'Davis Solid Reactant') {
                    if (node.parameters['davis_c0'] === undefined) updates['davis_c0'] = 2050.0;
                    if (node.parameters['davis_s1'] === undefined) updates['davis_s1'] = 2.12;
                    if (node.parameters['davis_gamma0'] === undefined) updates['davis_gamma0'] = 0.65;
                    if (node.parameters['davis_cv'] === undefined) updates['davis_cv'] = 1000.0;
                    if (node.parameters['davis_t0'] === undefined) updates['davis_t0'] = 293.0;
                    if (node.parameters['davis_rho0'] === undefined) updates['davis_rho0'] = node.parameters['density'] || 1895.0;
                } else if (value === 'Mie-Grüneisen Shock Reactant') {
                    if (node.parameters['mg_c0'] === undefined) updates['mg_c0'] = 2500.0;
                    if (node.parameters['mg_s'] === undefined) updates['mg_s'] = 1.5;
                    if (node.parameters['mg_gamma0'] === undefined) updates['mg_gamma0'] = 1.0;
                }
            } else if (key === 'burn_model') {
                if (value === 'Programmed Wavefront Burn') {
                    if (node.parameters['det_vel'] === undefined) updates['det_vel'] = 6930.0;
                    if (node.parameters['detonation_energy'] === undefined) updates['detonation_energy'] = 4.29e6;
                    if (node.parameters['burn_zone_cells'] === undefined) updates['burn_zone_cells'] = 4;
                    if (node.parameters['tau_burn_min'] === undefined) updates['tau_burn_min'] = 1.0e-7;
                } else if (value === 'Lee-Tarver 3-Stage ODE') {
                    if (node.parameters['lt_I'] === undefined) updates['lt_I'] = 1.4e17;
                    if (node.parameters['lt_a'] === undefined) updates['lt_a'] = 0.0;
                    if (node.parameters['lt_b'] === undefined) updates['lt_b'] = 0.667;
                    if (node.parameters['lt_x'] === undefined) updates['lt_x'] = 20.0;
                    if (node.parameters['lt_G1'] === undefined) updates['lt_G1'] = 1.3e-14;
                    if (node.parameters['lt_c'] === undefined) updates['lt_c'] = 0.667;
                    if (node.parameters['lt_d'] === undefined) updates['lt_d'] = 0.277;
                    if (node.parameters['lt_y'] === undefined) updates['lt_y'] = 2.0;
                    if (node.parameters['lt_G2'] === undefined) updates['lt_G2'] = 4.0e-14;
                    if (node.parameters['lt_e'] === undefined) updates['lt_e'] = 0.333;
                    if (node.parameters['lt_g'] === undefined) updates['lt_g'] = 1.0;
                    if (node.parameters['lt_z'] === undefined) updates['lt_z'] = 2.0;
                    if (node.parameters['lt_F_ig_max'] === undefined) updates['lt_F_ig_max'] = 0.3;
                    if (node.parameters['lt_F_G1_max'] === undefined) updates['lt_F_G1_max'] = 0.5;
                    if (node.parameters['lt_F_G2_min'] === undefined) updates['lt_F_G2_min'] = 0.5;
                    if (node.parameters['jwlr_A'] === undefined) updates['jwlr_A'] = 7.32e14;
                    if (node.parameters['jwlr_B'] === undefined) updates['jwlr_B'] = -5.2654e9;
                    if (node.parameters['jwlr_R1'] === undefined) updates['jwlr_R1'] = 14.1;
                    if (node.parameters['jwlr_R2'] === undefined) updates['jwlr_R2'] = 1.41;
                    if (node.parameters['jwlr_omega'] === undefined) updates['jwlr_omega'] = 0.8867;
                    if (node.parameters['jwlr_Cv'] === undefined) updates['jwlr_Cv'] = 2.7806e6;
                    if (node.parameters['jwlr_T0'] === undefined) updates['jwlr_T0'] = 298.0;
                    if (node.parameters['mixture_rule'] === undefined) updates['mixture_rule'] = 'Pressure Equilibrium (Volume Additive)';
                } else if (value === 'CREST Shock Entropy Kinetics') {
                    if (node.parameters['crest_b1'] === undefined) updates['crest_b1'] = 1.2e7;
                    if (node.parameters['crest_c1'] === undefined) updates['crest_c1'] = 0.67;
                    if (node.parameters['crest_m1'] === undefined) updates['crest_m1'] = 2.5;
                    if (node.parameters['crest_b2'] === undefined) updates['crest_b2'] = 3.5e6;
                    if (node.parameters['crest_c2'] === undefined) updates['crest_c2'] = 0.50;
                    if (node.parameters['crest_c3'] === undefined) updates['crest_c3'] = 0.67;
                    if (node.parameters['crest_m2'] === undefined) updates['crest_m2'] = 1.5;
                    if (node.parameters['crest_s0'] === undefined) updates['crest_s0'] = 100.0;
                    if (node.parameters['crest_s_threshold'] === undefined) updates['crest_s_threshold'] = 45.0;
                    if (node.parameters['crest_awe_K0s'] === undefined) updates['crest_awe_K0s'] = 14.24525e9;
                    if (node.parameters['crest_awe_A1'] === undefined) updates['crest_awe_A1'] = 2.417494;
                    if (node.parameters['crest_awe_A2'] === undefined) updates['crest_awe_A2'] = 2.208027;
                    if (node.parameters['crest_awe_A3'] === undefined) updates['crest_awe_A3'] = 0.0;
                    if (node.parameters['crest_awe_B1'] === undefined) updates['crest_awe_B1'] = 0.0;
                    if (node.parameters['crest_awe_B2'] === undefined) updates['crest_awe_B2'] = 0.0;
                    if (node.parameters['crest_awe_B3'] === undefined) updates['crest_awe_B3'] = 0.0;
                    if (node.parameters['crest_awe_fc'] === undefined) updates['crest_awe_fc'] = 0.0;
                    if (node.parameters['crest_awe_delta'] === undefined) updates['crest_awe_delta'] = 0.0;
                    if (node.parameters['crest_awe_Gamma1'] === undefined) updates['crest_awe_Gamma1'] = 32.33557;
                    if (node.parameters['crest_awe_Gamma2'] === undefined) updates['crest_awe_Gamma2'] = 3.596933;
                    if (node.parameters['crest_awe_gamma00'] === undefined) updates['crest_awe_gamma00'] = 0.4;
                    if (node.parameters['crest_awe_m'] === undefined) updates['crest_awe_m'] = 2.0;
                    if (node.parameters['crest_awe_c0'] === undefined) updates['crest_awe_c0'] = 0.0;
                    if (node.parameters['crest_awe_c1'] === undefined) updates['crest_awe_c1'] = 2.0;
                    if (node.parameters['crest_awe_c2'] === undefined) updates['crest_awe_c2'] = 2.2e8;
                    if (node.parameters['crest_awe_c3'] === undefined) updates['crest_awe_c3'] = 2.5;
                    if (node.parameters['crest_awe_c6'] === undefined) updates['crest_awe_c6'] = 0.0;
                    if (node.parameters['crest_awe_c8'] === undefined) updates['crest_awe_c8'] = 1.6e-4;
                    if (node.parameters['crest_awe_c9'] === undefined) updates['crest_awe_c9'] = 1.0;
                    if (node.parameters['crest_awe_c10'] === undefined) updates['crest_awe_c10'] = 4.0e5;
                    if (node.parameters['crest_awe_c11'] === undefined) updates['crest_awe_c11'] = 1.8;
                    if (node.parameters['crest_awe_c12'] === undefined) updates['crest_awe_c12'] = 0.0;
                    if (node.parameters['crest_awe_c13'] === undefined) updates['crest_awe_c13'] = 0.0;
                }
            } else if (key === 'product_model') {
                if (value === 'Davis Detonation Product') {
                    if (node.parameters['davis_a'] === undefined) updates['davis_a'] = 2.85;
                    if (node.parameters['davis_b'] === undefined) updates['davis_b'] = 1.10;
                    if (node.parameters['davis_k'] === undefined) updates['davis_k'] = 1.35;
                    if (node.parameters['davis_vc'] === undefined) updates['davis_vc'] = 0.65;
                    if (node.parameters['davis_pc'] === undefined) updates['davis_pc'] = 12.5e9;
                    if (node.parameters['davis_q_det'] === undefined) updates['davis_q_det'] = node.parameters['detonation_energy'] || 3.90e6;
                } else if (value === 'JWL Product Gas') {
                    if (node.parameters['jwl_A'] === undefined) updates['jwl_A'] = 373.77e9;
                    if (node.parameters['jwl_B'] === undefined) updates['jwl_B'] = 3.747e9;
                    if (node.parameters['jwl_R1'] === undefined) updates['jwl_R1'] = 4.15;
                    if (node.parameters['jwl_R2'] === undefined) updates['jwl_R2'] = 0.90;
                    if (node.parameters['jwl_omega'] === undefined) updates['jwl_omega'] = 0.35;
                    if (node.parameters['detonation_energy'] === undefined) updates['detonation_energy'] = 4.29e6;
                }
            }
        } else if (node.type === 'Material' && !['preset', 'base_preset', 'material_model', 'name', 'color', 'charge_target', 'seabed_target', 'ambient_air_target', 'water_target', 'domain_target', 'body_target', 'composition', 'material_type', 'provenance', 'reference', 'description', 'notes', 'tags', 'transfer_scheme', 'smooth_plastic_strain', 'enable_crack_splitting', 'enable_gas_splitting', 'mpm_formulation'].includes(key)) {
            updates['preset'] = 'Custom';
            updates['provenance'] = 'user';
        } else if (key === 'space_time_scheme') {
            if (node.type === 'CFDSolver' || node.type === 'CFDSolver2D' || node.type === 'CFDSolver3D') {
                let s_order = 2;
                let t_order = 4;
                if (value === 'ADER-2 (2nd-Order Space/Time)') {
                    s_order = 2;
                    t_order = (node.type === 'CFDSolver3D') ? 5 : 2;
                } else if (value === 'ADER-3 (3rd-Order Space/Time)') {
                    s_order = 3;
                    t_order = (node.type === 'CFDSolver3D') ? 6 : 3;
                } else {
                    s_order = 2;
                    t_order = 4;
                }
                updates['space_time_scheme'] = value;
                updates['spatial_order'] = s_order;
                updates['temporal_order'] = t_order;
            }
        } else if (node.type === 'FEMObject3D' && (key === 'shape_type' || key === 'mesh_source')) {
            if (key === 'shape_type') {
                updates['mesh_source'] = value === 'Cylinder' ? 'Cylinder Generator' : (value === 'Sphere' ? 'Sphere Generator' : (value === 'STL' ? 'STL File' : (value === 'Plate' ? 'Plate Generator' : (value === 'LS-DYNA File' ? 'LS-DYNA Keyword File' : 'Box Generator'))));
            } else if (key === 'mesh_source') {
                updates['shape_type'] = value === 'Cylinder Generator' ? 'Cylinder' : (value === 'Sphere Generator' ? 'Sphere' : (value === 'STL File' ? 'STL' : (value === 'Plate Generator' ? 'Plate' : (value === 'LS-DYNA Keyword File' ? 'LS-DYNA File' : 'Box'))));
            }
        } else if (node.type === 'MPMObject3D' && ((key === 'shape_type' && value === 'STL') || (key === 'origin_mode' && value === 'CAD Origin'))) {
            if (key === 'shape_type' && value === 'STL') {
                updates['origin_mode'] = node.parameters['origin_mode'] || 'CAD Origin';
            }
            if (Number(node.parameters['pos_x']) === 0.5 && Number(node.parameters['pos_y']) === 0.5 && Number(node.parameters['pos_z']) === 0.5) {
                updates['pos_x'] = 0.0;
                updates['pos_y'] = 0.0;
                updates['pos_z'] = 0.0;
            }
        } else if (node.type === 'STLGeometry' && ['origin_mode', 'scale_x', 'scale_y', 'scale_z', 'pos_x', 'pos_y', 'pos_z', 'rot_x', 'rot_y', 'rot_z', 'voxelization_method'].includes(key)) {
            updates['geometry_hash'] = 'stl_' + Math.floor(Math.random() * 1000000).toString(36);
        } else if (key === 'stl_file') {
            updates['geometry_hash'] = 'stl_' + Math.floor(Math.random() * 1000000).toString(36);
        } else if (key === 'k_file') {
            updates['geometry_hash'] = 'k_' + Math.floor(Math.random() * 1000000).toString(36);
        }

        if (key === 'water_discretization_mode') {
            if (updates[key] === 'Pure FV') updates[key] = 'Pure_FV';
            else if (updates[key] === 'Spherical MPM Sleeve') updates[key] = 'Spherical_MPM_Sleeve';
            else if (updates[key] === 'Full Column MPM Cylinder') updates[key] = 'Full_Column_MPM_Cylinder';
        } else if (key === 'seabed_mesh_type') {
            if (updates[key] === 'Pure FV') updates[key] = 'Pure_FV';
            else if (updates[key] === 'Pure Hex8 FEM') updates[key] = 'Pure_Hex8_FEM';
            else if (updates[key] === 'Hybrid MPM Crater FEM Far-Field') updates[key] = 'Hybrid_MPM_Crater_FEM_FarField';
            else if (updates[key] === 'Full Domain MPM') updates[key] = 'Full_Domain_MPM';
            else if (updates[key] === 'Local Crater MPM') updates[key] = 'Local_Crater_MPM';
            else if (updates[key] === 'Pure MPM') updates[key] = 'Pure_MPM';
        }

        // Mutate node.parameters in-place immediately for closures
        Object.assign(node.parameters, updates);

        const isVisualOnly = NON_PHYSICAL_NODE_TYPES.has(node.type) || DISPLAY_ONLY_KEYS.has(key);

        if (isVisualOnly) {
            this.updateDisplayParam(node, key, value);
        } else {
            this.stateManager.updateNodeParameters(node.id, updates);
            const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
            const syncedNode = owningModel?.nodes.find(n => n.id === node.id);
            if (syncedNode) {
                node.parameters = { ...syncedNode.parameters };
            }
            if (owningModel && (key === 'water_discretization_mode' || key === 'seabed_mesh_type')) {
                this.stateManager.setModelStatus(owningModel.id, 'UNINITIALIZED');
            }
            const isDynamicSolverNode = (
                node.type === 'CFDSolver' || node.type === 'CFDSolver2D' || node.type === 'CFDSolver3D' ||
                node.type === 'MarineHarbourDomain' || node.type === 'MPMDomain2D' || node.type === 'MPMDomain3D' ||
                node.type === 'SPHDomain3D' ||
                node.type === 'FEMDomain3D' || node.type === 'FSICoupler2D' || node.type === 'FSICoupler3D' ||
                node.type === 'FEMFSICoupler3D'
            );
            if (owningModel && isDynamicSolverNode && (key === 'endtime' || key === 'cfl')) {
                const mStatus = this.stateManager.getModelStatus(owningModel.id);
                const net = (window as any).networkManager;
                if (net && net.isConnected() && (mStatus === 'INITIALIZED' || mStatus === 'RUNNING' || mStatus === 'PAUSED')) {
                    let scope = '1d';
                    if (node.type === 'SPHDomain3D') scope = 'sph_3d';
                    else if (node.type === 'CFDSolver3D' || node.type === 'MarineHarbourDomain' || node.type === 'MPMDomain3D' || node.type === 'FEMDomain3D' || node.type === 'FSICoupler3D' || node.type === 'FEMFSICoupler3D') scope = '3d';
                    else if (node.type === 'CFDSolver2D' || node.type === 'MPMDomain2D' || node.type === 'FSICoupler2D') scope = '2d';
                    if (key === 'endtime') {
                        net.send({
                            command: 'UPDATE_ENDTIME',
                            modelId: owningModel.id,
                            endtime: Number(value),
                            scope
                        });
                    } else {
                        net.send({
                            command: 'UPDATE_CFL',
                            modelId: owningModel.id,
                            cfl: Number(value),
                            scope
                        });
                    }
                }
            }
        }

        // Live update stats card & discretization rows immediately
        this.updateLiveStats(node);

        const structuralKeys = [
            'material_model', 'material_type', 'preset', 'composition', 'charge_shape',
            'shape_type', 'dimension', 'space_time_scheme', 'init_mode',
            'ale_mode', 'flux_scheme', 'enable_gas_splitting', 'enable_hydrostatic_init',
            'solid_model', 'burn_model', 'product_model', 'afterburn_enabled',
            'enable_heterogeneity', 'enable_anisotropy',
            'erosion_source', 'enable_strain_erosion', 'enable_stress_erosion', 'enable_damage_erosion', 'enable_timestep_erosion', 'enable_density_erosion', 'erode_to_fv_grid',
            'kc_auto_generate', 'directional_crack_band', 'enable_directional_crack_band',
            'contact_method', 'bardenhagen_initial_tie', 'enable_impact_welding', 'enable_frictional_heating', 'enable_thermal_conduction', 'smooth_plastic_strain', 'enable_crack_splitting', 'mpm_formulation', 'enable_dem_contact', 'dem_contact_mode',
            'export_fem', 'export_mpm', 'export_mpm_density_grid', 'export_stl_faces', 'tessellate_stl_faces',
            'showFEMMesh', 'showMPMParticles', 'showRebar', 'showBeams', 'show_stl', 'show_gauges',
            'water_discretization_mode', 'seabed_mesh_type', 'roi_enabled', 'trigger_type'
        ];
        if (structuralKeys.includes(key)) {
            this.render(true);
        }
    }

    public updateLiveStats(node?: Node): void {
        if (!this.rootElement) return;
        const targetId = node?.id || this.currentNodeId;
        if (!targetId) return;
        const state = this.stateManager.getCurrentState();
        let targetNode = state?.nodes.find(n => n.id === targetId);
        if (!targetNode) {
            for (const m of this.stateManager.getAllModels()) {
                targetNode = m.nodes.find(n => n.id === targetId);
                if (targetNode) break;
            }
        }
        if (!targetNode && node) {
            targetNode = node;
        }
        if (!targetNode) return;
        
        // 1. Update top entity stats card
        const statsBox = this.rootElement.querySelector('.property-entity-stats-card') as HTMLElement;
        if (statsBox) {
            const html = getEntityStatsHTML(targetNode, state ?? undefined);
            if (html) {
                statsBox.innerHTML = html;
                statsBox.style.display = '';
            } else {
                statsBox.innerHTML = '';
                statsBox.style.display = 'none';
            }
        }

        // 2. Update Eulerian Background Grid / Discretization stat rows if present
        const meshCounts = resolveMeshCounts(targetNode, state ?? undefined);
        const statRows = this.rootElement.querySelectorAll('.property-stat-row');
        statRows.forEach(row => {
            const labelEl = row.querySelector('.stat-key');
            const valEl = row.querySelector('.stat-val') as HTMLElement;
            if (!labelEl || !valEl) return;
            const label = labelEl.textContent?.trim();
            if (label === 'Eulerian Background Grid') {
                valEl.textContent = `${meshCounts.totalCells.toLocaleString()} cells (${meshCounts.dimension})`;
            } else if (label === 'Total Grid Cells') {
                valEl.textContent = `${meshCounts.totalCells.toLocaleString()} cells`;
            } else if (label === 'Calculated 3D Grid') {
                valEl.textContent = `${meshCounts.nx} × ${meshCounts.ny} × ${meshCounts.nz} cells`;
            } else if (label === 'Calculated 2D Grid') {
                valEl.textContent = `${meshCounts.nr} × ${meshCounts.nz} cells`;
            } else if (label === 'Calculated 1D Cells') {
                valEl.textContent = `${meshCounts.n_cells.toLocaleString()} cells`;
            } else if (label === 'Domain Bounds Box') {
                valEl.textContent = `${(meshCounts.dim_x ?? 1).toFixed(3)} × ${(meshCounts.dim_y ?? 1).toFixed(3)} × ${(meshCounts.dim_z ?? 1).toFixed(3)} m`;
            } else if (label === 'Domain Volume') {
                valEl.textContent = `${(meshCounts.volume ?? 0).toFixed(4)} m³`;
            }
        });

        if (targetNode.type === 'FEMObject3D') {
            const vHint = this.rootElement.querySelector('[data-fem-obj-stat="voxel_inherit"]') as HTMLElement | null;
            if (vHint) {
                const rawV = Number(targetNode.parameters?.['voxel_size'] ?? 0);
                const { voxelH } = resolveFEMObjectVoxelAndTopology(targetNode, state ?? undefined);
                if (!(rawV > 1e-9)) {
                    if (voxelH > 1e-9) {
                        const mmStr = `${Number((voxelH * 1000).toPrecision(4))} mm`;
                        vHint.style.color = '#38bdf8';
                        vHint.textContent = `0 = Inherit (${voxelH} m / ${mmStr} from FEM Voxel Grid)`;
                    } else {
                        vHint.style.color = '#94a3b8';
                        vHint.textContent = '0 = Structured nx×ny×nz (no Voxel Grid)';
                    }
                } else {
                    const mmStr = `${Number((rawV * 1000).toPrecision(4))} mm`;
                    vHint.style.color = '#4ade80';
                    vHint.textContent = `Per-body override (${mmStr}) · set 0 to inherit`;
                }
            }
        }

        // 3. Live-update Material non-standard parameter row highlights and preset dropdown
        if (targetNode.type === 'Material') {
            const diff = getMaterialPresetDiff(targetNode.parameters);
            const modMap = new Map<string, MaterialPresetDiffItem>();
            if (diff.basePreset) {
                diff.modifiedParams.forEach(m => modMap.set(m.key, m));
            }
            const rows = this.rootElement.querySelectorAll('.property-row[data-param-key]') as NodeListOf<HTMLTableRowElement>;
            rows.forEach(row => {
                const pKey = row.dataset.paramKey;
                if (pKey) {
                    this.applyRowModifiedState(row, modMap.get(pKey), targetNode!);
                }
            });
            const presetSel = this.rootElement.querySelector('select[data-param-key="preset"]') as HTMLSelectElement | null;
            if (presetSel) {
                const existingModOpt = presetSel.querySelector('option[value="__modified__"]') as HTMLOptionElement | null;
                if (diff.isModified && diff.basePreset) {
                    if (!existingModOpt) {
                        const modEl = document.createElement('option');
                        modEl.value = '__modified__';
                        modEl.textContent = `Modified: ${diff.basePreset}`;
                        modEl.disabled = true;
                        presetSel.insertBefore(modEl, presetSel.firstChild);
                        modEl.selected = true;
                    } else {
                        existingModOpt.textContent = `Modified: ${diff.basePreset}`;
                        existingModOpt.selected = true;
                    }
                } else if (existingModOpt) {
                    existingModOpt.remove();
                    const curPreset = String(targetNode.parameters['preset'] ?? '');
                    if (curPreset) presetSel.value = curPreset;
                }
            }
        }
    }

    public syncValuesInPlace(node?: Node): void {
        if (!this.rootElement) return;
        const targetId = node?.id || this.currentNodeId;
        if (!targetId) return;
        const state = this.stateManager.getCurrentState();
        let targetNode = state?.nodes.find(n => n.id === targetId);
        if (!targetNode && node) {
            targetNode = node;
        }
        if (!targetNode) return;

        // 1. Update live discretization and entity statistics cards
        this.updateLiveStats(targetNode);

        // 2. Synchronize header custom entity name if not currently focused
        const nameInput = this.rootElement.querySelector('.header-name-input') as HTMLInputElement | null;
        if (nameInput && document.activeElement !== nameInput) {
            const desiredName = targetNode.parameters?.name || targetNode.id;
            if (nameInput.value !== desiredName) {
                nameInput.value = desiredName;
            }
        }

        // 3. Synchronize parameter widgets
        if (targetNode.parameters) {
            for (const [key, value] of Object.entries(targetNode.parameters)) {
                const elements = this.rootElement.querySelectorAll(`[data-param-key="${key}"]`);
                elements.forEach((el) => {
                    if (document.activeElement === el || el.contains(document.activeElement)) {
                        return;
                    }

                    const input = (el.matches('input, select, textarea') ? el : el.querySelector('input, select, textarea')) as HTMLInputElement | HTMLSelectElement | HTMLTextAreaElement | null;
                    if (!input) return;

                    if (input.type === 'checkbox') {
                        (input as HTMLInputElement).checked = Boolean(value);
                    } else if (input.type === 'range') {
                        const rInput = input as HTMLInputElement;
                        rInput.value = String(value ?? 0);
                        const sliderBox = rInput.closest('.property-slider-box') || rInput.closest('.property-float-input-box');
                        const valDisplay = sliderBox?.querySelector('.property-slider-val');
                        if (valDisplay) {
                            valDisplay.textContent = Number(value ?? 0).toFixed(2);
                        }
                        const numDisplay = sliderBox?.querySelector('input[type="number"]') as HTMLInputElement | null;
                        if (numDisplay && document.activeElement !== numDisplay) {
                            numDisplay.value = Number(value ?? 0).toString();
                        }
                    } else if (input.tagName === 'SELECT') {
                        const sel = input as HTMLSelectElement;
                        if (key === 'preset' && sel.querySelector('option[value="__modified__"]')) {
                            return;
                        }
                        let strVal = String(value ?? '');
                        let hasEnabledDisabled = false;
                        for (let i = 0; i < sel.options.length; i++) {
                            if (sel.options[i].value === 'Enabled' || sel.options[i].value === 'Disabled') {
                                hasEnabledDisabled = true;
                                break;
                            }
                        }
                        if (hasEnabledDisabled) {
                            if (value === true || strVal === 'true' || strVal === 'Enabled') strVal = 'Enabled';
                            else if (value === false || strVal === 'false' || strVal === 'Disabled') strVal = 'Disabled';
                        }
                        if (sel.value !== strVal || sel.selectedIndex < 0) {
                            let matched = false;
                            for (let i = 0; i < sel.options.length; i++) {
                                const optVal = sel.options[i].value;
                                if (optVal === strVal || (strVal !== '' && optVal.toLowerCase() === strVal.toLowerCase())) {
                                    sel.selectedIndex = i;
                                    matched = true;
                                    break;
                                }
                            }
                            if (!matched && strVal !== '') {
                                const customOpt = document.createElement('option');
                                customOpt.value = strVal;
                                customOpt.textContent = strVal;
                                sel.appendChild(customOpt);
                                sel.value = strVal;
                            } else if (!matched && sel.selectedIndex < 0 && sel.options.length > 0) {
                                sel.selectedIndex = 0;
                            }
                        }
                    } else {
                        const strVal = value !== undefined && value !== null ? String(value) : '';
                        if (input.value !== strVal) {
                            input.value = strVal;
                        }
                    }
                });
            }
        }

        // 4. Synchronize slice inspector if active
        const selectedSliceIdx = this.stateManager.getSelectedSliceIndex();
        if (selectedSliceIdx !== null) {
            const slices = this.getSlicesForNode(targetNode);
            const slice = slices[selectedSliceIdx];
            if (slice) {
                this.syncSliceControlsInPlace(slice);
            }
        }
        if (targetNode) {
            const node = targetNode;
            const state = this.stateManager.getCurrentState();
            if (node.type === 'MPMObject3D' || node.type === 'MPMObject2D' || node.type === 'SPHObject3D') {
                const pRow = this.rootElement.querySelector('[data-mpm-stat="particles"] td:last-child');
                const sRow = this.rootElement.querySelector('[data-mpm-stat="spacing"] td:last-child');
                const mRow = this.rootElement.querySelector('[data-mpm-stat="memory"] td:last-child');
                if (pRow || sRow || mRow) {
                    const mpmCounts = resolveMPMCounts(node, state ?? undefined);
                    if (pRow) pRow.textContent = `${mpmCounts.estParticles?.toLocaleString()} particles (PPC = ${mpmCounts.ppc})`;
                    if (sRow) sRow.textContent = `${((mpmCounts.p_dx ?? 0.01) * 1000).toFixed(2)} mm`;
                    if (mRow) mRow.textContent = `RAM ${(mpmCounts.ramMB ?? 0).toFixed(1)} MB · VRAM ${(mpmCounts.vramMB ?? 0).toFixed(1)} MB`;
                }
            } else if (node.type === 'MPMDomain3D' || node.type === 'MPMDomain2D' || node.type === 'SPHDomain3D') {
                const bRow = this.rootElement.querySelector('[data-mpm-domain-stat="bodies"] td:last-child');
                const pRow = this.rootElement.querySelector('[data-mpm-domain-stat="particles"] td:last-child');
                const vRow = this.rootElement.querySelector('[data-mpm-domain-stat="vram"] td:last-child');
                const gRow = this.rootElement.querySelector('[data-mpm-domain-stat="grid_vram"] td:last-child');
                if (bRow || pRow || vRow || gRow) {
                    const mpmCounts = resolveMPMCounts(node, state ?? undefined);
                    const live = mpmCounts.liveStats;
                    const fmtMB = (mb: number) => mb >= 1024 ? `${(mb / 1024).toFixed(2)} GB` : `${mb.toFixed(1)} MB`;
                    const dispPts = (live && live.activeParticles > 0) ? live.activeParticles : (mpmCounts.connectedParticles ?? 0);
                    const ptsSuffix = (live && live.activeParticles > 0) ? ' particles (LIVE)' : ' particles (est.)';
                    const soaMb = (live && live.vramSoAMB > 0) ? live.vramSoAMB : (mpmCounts.totalVramMB ?? 0);
                    if (bRow) bRow.textContent = `${mpmCounts.objCount} objects`;
                    if (pRow) pRow.textContent = `${dispPts.toLocaleString()}${ptsSuffix}`;
                    if (vRow) vRow.textContent = `${fmtMB(soaMb)} (${mpmCounts.bytesPerParticle ?? (node.type === 'SPHDomain3D' ? 188 : 116)} B/p)`;
                    if (gRow) {
                        gRow.textContent = node.type === 'SPHDomain3D'
                            ? `${fmtMB(soaMb)} total (0 B Volumetric Grid · 3-Level Spatial Hash)`
                            : ((live && live.vramTotalMB > 0)
                                ? `${fmtMB(live.vramTotalMB)} total (Grid ${fmtMB(live.vramGridMB)}${live.vramDfgsMB > 0 ? ` · DFGS ${fmtMB(live.vramDfgsMB)}` : ''})`
                                : `${fmtMB(mpmCounts.estTotalVramMB ?? soaMb)} total (Grid ${fmtMB(mpmCounts.estGridVramMB ?? 0)}${(mpmCounts.estDfgsVramMB ?? 0) > 0 ? ` · DFGS ${fmtMB(mpmCounts.estDfgsVramMB ?? 0)}` : ''})`);
                    }
                }
            } else if (node.type === 'FEMObject3D') {
                const eRow = this.rootElement.querySelector('[data-fem-stat="elements"] td:last-child');
                const nRow = this.rootElement.querySelector('[data-fem-stat="nodes"] td:last-child');
                const dRow = this.rootElement.querySelector('[data-fem-stat="spacing"] td:last-child');
                const volRow = this.rootElement.querySelector('[data-fem-stat="volume"] td:last-child');
                const vRow = this.rootElement.querySelector('[data-fem-stat="vram"] td:last-child');
                if (eRow || nRow || dRow || volRow || vRow) {
                    const femCounts = resolveFEMCounts(node, state ?? undefined);
                    const topoLbl = (femCounts.elementTopology === 'Tet4_ANP' || femCounts.elementTopology === 'Tet4') ? 'Tet4' : 'Hex8';
                    if (eRow) eRow.textContent = `${femCounts.numElements.toLocaleString()} ${topoLbl} elements${femCounts.isVoxelized ? ' (Voxel)' : ''}`;
                    if (nRow) nRow.textContent = `${femCounts.numNodes.toLocaleString()} nodes`;
                    if (dRow) dRow.textContent = `${((femCounts.dx ?? 0.01) * 1000).toFixed(2)} × ${((femCounts.dy ?? 0.01) * 1000).toFixed(2)} × ${((femCounts.dz ?? 0.01) * 1000).toFixed(2)} mm`;
                    if (volRow) volRow.textContent = `${(femCounts.volume ?? 0).toFixed(6)} m³`;
                    if (vRow) vRow.textContent = `${(femCounts.vramMB ?? 0).toFixed(2)} MB`;
                }
            } else if (node.type === 'FEMDomain3D') {
                const femCounts = resolveFEMCounts(node, state ?? undefined);
                const topoLbl = (femCounts.elementTopology === 'Tet4_ANP' || femCounts.elementTopology === 'Tet4') ? 'Tet4' : 'Hex8';
                this.rootElement.querySelectorAll('[data-fem-domain-stat="bodies"] td:last-child').forEach(el => { el.textContent = `${femCounts.objCount} bodies`; });
                this.rootElement.querySelectorAll('[data-fem-domain-stat="elements"] td:last-child').forEach(el => { el.textContent = `${femCounts.totalElements.toLocaleString()} ${topoLbl} elements`; });
                this.rootElement.querySelectorAll('[data-fem-domain-stat="nodes"] td:last-child').forEach(el => { el.textContent = `~${femCounts.totalNodes.toLocaleString()} nodes`; });
                this.rootElement.querySelectorAll('[data-fem-domain-stat="vram"] td:last-child').forEach(el => { el.textContent = `${(femCounts.totalVramMB ?? 0).toFixed(2)} MB`; });
                this.rootElement.querySelectorAll('[data-fem-domain-stat="debris"] td:last-child').forEach(el => { el.textContent = `${femCounts.maxDebrisParticles.toLocaleString()} particles (${femCounts.mpmParticlesPerElem} pts/elem)`; });
            } else if (isDomainMesh3DNode(node.type) || isDomainMesh2DNode(node.type) || node.type === 'DomainMesh') {
                const meshCounts = resolveMeshCounts(node, state ?? undefined);
                const gRow = this.rootElement.querySelector('[data-mesh-stat="grid"] td:last-child');
                const tRow = this.rootElement.querySelector('[data-mesh-stat="total"] td:last-child');
                const bRow = this.rootElement.querySelector('[data-mesh-stat="bounds"] td:last-child');
                const vRow = this.rootElement.querySelector('[data-mesh-stat="volume"] td:last-child');
                const fRow = this.rootElement.querySelector('[data-mesh-stat="fem_elements"] td:last-child');
                const pRow = this.rootElement.querySelector('[data-mesh-stat="mpm_particles"] td:last-child');
                if (gRow) gRow.textContent = meshCounts.dimension === '3D' ? `${meshCounts.nx} × ${meshCounts.ny} × ${meshCounts.nz} cells` : `${meshCounts.nr} × ${meshCounts.nz} cells`;
                if (tRow) tRow.textContent = `${meshCounts.totalCells.toLocaleString()} cells`;
                if (bRow) bRow.textContent = `${(meshCounts.dim_x ?? 1).toFixed(3)} × ${(meshCounts.dim_y ?? 1).toFixed(3)} × ${(meshCounts.dim_z ?? 1).toFixed(3)} m`;
                if (vRow) vRow.textContent = `${(meshCounts.volume ?? 0).toFixed(4)} m³`;
                if (fRow) {
                    const femDomain = state?.nodes.find(n => n.type === 'FEMDomain3D');
                    if (femDomain) {
                        const fCounts = resolveFEMCounts(femDomain, state ?? undefined);
                        const topoLbl = (fCounts.elementTopology === 'Tet4_ANP' || fCounts.elementTopology === 'Tet4') ? 'Tet4' : 'Hex8';
                        fRow.textContent = `${fCounts.totalElements.toLocaleString()} ${topoLbl} elements (${fCounts.objCount} bodies)`;
                    }
                }
                if (pRow) {
                    const mpmDomain = state?.nodes.find(n => n.type === 'MPMDomain3D' || n.type === 'MPMDomain2D' || n.type === 'SPHDomain3D');
                    if (mpmDomain) {
                        const mCounts = resolveMPMCounts(mpmDomain, state ?? undefined);
                        const live = mCounts.liveStats;
                        const pts = (live && live.activeParticles > 0) ? live.activeParticles : (mCounts.connectedParticles ?? 0);
                        const liveTag = (live && live.activeParticles > 0) ? ' LIVE' : '';
                        pRow.textContent = `${pts.toLocaleString()} particles${liveTag} (${mCounts.objCount} bodies)`;
                    }
                }
            }
            const vpMpmRow = this.rootElement.querySelector('[data-vp-stat="mpm_particles"] td:last-child');
            if (vpMpmRow) {
                const mpmDom = state?.nodes.find(n => n.type === 'MPMDomain3D' || n.type === 'MPMDomain2D' || n.type === 'SPHDomain3D');
                if (mpmDom) {
                    const mc = resolveMPMCounts(mpmDom, state ?? undefined);
                    const live = mc.liveStats;
                    const pts = (live && live.activeParticles > 0) ? live.activeParticles : (mc.connectedParticles ?? 0);
                    const liveTag = (live && live.activeParticles > 0) ? ' LIVE' : '';
                    vpMpmRow.textContent = `${pts.toLocaleString()} particles${liveTag}`;
                }
            }
        }
    }

    private syncSliceControlsInPlace(slice: any): void {
        const sliceControls = this.rootElement.querySelectorAll('[data-slice-key]');
        sliceControls.forEach((el) => {
            if (document.activeElement === el || el.contains(document.activeElement)) return;
            const sliceKey = (el as HTMLElement).dataset.sliceKey;
            if (!sliceKey || slice[sliceKey] === undefined) return;
            const value = slice[sliceKey];
            const input = (el.matches('input, select, textarea') ? el : el.querySelector('input, select, textarea')) as HTMLInputElement | HTMLSelectElement | null;
            if (!input) return;

            if (input.type === 'checkbox') {
                input.checked = Boolean(value);
            } else if (input.type === 'range') {
                input.value = String(value ?? 0);
                const sliderBox = input.closest('.property-slider-box') || input.closest('.property-float-input-box');
                const valDisplay = sliderBox?.querySelector('.property-slider-val');
                if (valDisplay) valDisplay.textContent = Number(value ?? 0).toFixed(2);
                const numDisplay = sliderBox?.querySelector('input[type="number"]') as HTMLInputElement | null;
                if (numDisplay && document.activeElement !== numDisplay) numDisplay.value = Number(value ?? 0).toString();
            } else if (input.tagName === 'SELECT') {
                if (input.value !== String(value)) input.value = String(value);
            } else {
                if (input.value !== String(value)) input.value = String(value);
            }
        });
    }

    private formatKeyToLabel(key: string): string {
        return key
            .split('_')
            .map(word => word.charAt(0).toUpperCase() + word.slice(1))
            .join(' ');
    }

    private getRawVisibleParameterKeys(node: Node): string[] {
        if (node.type === 'Material') {
            syncMPMMaterialParameters(node, node.parameters);
            
            const matModel = node.parameters['material_model'] || 'Hypoelastic';

            if (matModel === 'Ideal Gas') {
                return ['ambient_air_target', 'material_model', 'preset', 'density', 'atm_pressure', 'atm_temperature', 'initial_temperature', 'gamma', 'ideal_R', 'enable_gas_splitting'];
            } else if (matModel === 'JWL Detonation Gas') {
                return [
                    'material_model', 'preset', 'composition', 'rho', 'detonation_energy', 'det_vel', 'initial_temperature',
                    'jwl_A', 'jwl_B', 'jwl_R1', 'jwl_R2', 'jwl_omega',
                    'afterburn_enabled', 'afterburn_energy', 'afterburn_fuel_fraction', 'afterburn_stoich_ratio',
                    'afterburn_ignition_temp', 'afterburn_tau_chem', 'afterburn_c_edc', 'afterburn_tau_expansion',
                    'afterburn_ambient_o2_fraction', 'enable_gas_splitting'
                ];
            } else if (matModel === 'Ideal Gas Charge') {
                return ['material_model', 'preset', 'composition', 'ideal_rho_0', 'ideal_e_0', 'initial_temperature', 'ideal_gamma', 'ideal_R', 'enable_gas_splitting'];
            }

            if (!node.parameters['material_model']) {
                node.parameters['material_model'] = 'Hypoelastic';
            }
            if (!node.parameters['preset']) {
                node.parameters['preset'] = getDefaultPresetForModel(node.parameters['material_model']);
            }

            const matModelResolved = node.parameters['material_model'] || 'Hypoelastic';
            const isEnergetic = ['JWL Programmed Burn', 'Lee-Tarver Ignition & Growth', 'CREST Reactive Burn', 'Davis Reactive Burn'].includes(matModelResolved);

            if (isEnergetic) {
                const keys: string[] = ['material_model', 'preset', 'transfer_scheme', 'solid_model', 'burn_model', 'product_model'];

                // Pillar 1: Solid Reactant EOS
                const solidModel = node.parameters['solid_model'] || (matModelResolved.includes('CREST') || matModelResolved.includes('Davis') ? 'Davis Solid Reactant' : 'Mie-Grüneisen Shock Reactant');
                keys.push('density', 'youngs_modulus', 'poissons_ratio', 'yield_stress');
                if (solidModel.includes('Davis')) {
                    keys.push('davis_c0', 'davis_s1', 'davis_gamma0', 'davis_cv', 'davis_t0', 'davis_rho0');
                } else if (solidModel.includes('JWL')) {
                    keys.push('jwlr_A', 'jwlr_B', 'jwlr_R1', 'jwlr_R2', 'jwlr_omega', 'jwlr_Cv', 'jwlr_T0', 'mixture_rule');
                } else {
                    keys.push('mg_c0', 'mg_s', 'mg_gamma0');
                }

                // Pillar 2: Reaction Kinetics
                const burnModel = node.parameters['burn_model'] || (matModelResolved === 'Lee-Tarver Ignition & Growth' ? 'Lee-Tarver 3-Stage ODE' : (matModelResolved === 'CREST Reactive Burn' ? 'CREST Shock Entropy Kinetics' : 'Programmed Wavefront Burn'));
                if (burnModel.includes('Lee-Tarver')) {
                    keys.push('det_vel', 'detonation_energy', 'lt_I', 'lt_a', 'lt_b', 'lt_x', 'lt_F_ig_max', 'lt_G1', 'lt_c', 'lt_d', 'lt_y', 'lt_F_G1_max', 'lt_G2', 'lt_e', 'lt_g', 'lt_z', 'lt_F_G2_min', 'jwlr_A', 'jwlr_B', 'jwlr_R1', 'jwlr_R2', 'jwlr_omega', 'jwlr_Cv', 'jwlr_T0', 'mixture_rule');
                } else if (burnModel.includes('CREST')) {
                    keys.push('crest_b1', 'crest_c1', 'crest_m1', 'crest_b2', 'crest_c2', 'crest_c3', 'crest_m2', 'crest_s0', 'crest_s_threshold', 'crest_awe_K0s', 'crest_awe_A1', 'crest_awe_A2', 'crest_awe_A3', 'crest_awe_B1', 'crest_awe_B2', 'crest_awe_B3', 'crest_awe_fc', 'crest_awe_delta', 'crest_awe_Gamma1', 'crest_awe_Gamma2', 'crest_awe_gamma00', 'crest_awe_m', 'crest_awe_c0', 'crest_awe_c1', 'crest_awe_c2', 'crest_awe_c3', 'crest_awe_c6', 'crest_awe_c8', 'crest_awe_c9', 'crest_awe_c10', 'crest_awe_c11', 'crest_awe_c12', 'crest_awe_c13');
                } else {
                    keys.push('det_vel', 'detonation_energy', 'burn_zone_cells', 'tau_burn_min');
                }

                // Pillar 3: Detonation Products EOS
                const prodModel = node.parameters['product_model'] || (matModelResolved.includes('CREST') || matModelResolved.includes('Davis') ? 'Davis Detonation Product' : 'JWL Product Gas');
                if (prodModel.includes('Davis')) {
                    keys.push('davis_a', 'davis_b', 'davis_k', 'davis_vc', 'davis_pc', 'davis_q_det');
                } else {
                    keys.push('jwl_A', 'jwl_B', 'jwl_R1', 'jwl_R2', 'jwl_omega');
                }
                keys.push(
                    'afterburn_enabled', 'afterburn_energy', 'afterburn_fuel_fraction', 'afterburn_stoich_ratio',
                    'afterburn_ignition_temp', 'afterburn_tau_chem', 'afterburn_c_edc', 'afterburn_tau_expansion',
                    'afterburn_ambient_o2_fraction',
                    'enable_density_erosion', 'erosion_min_density', 'erosion_min_density_ratio', 'erode_to_fv_grid', 'enable_gas_splitting'
                );

                return keys;
            }

            if (matModelResolved === 'Tait Water') {
                return [
                    'material_model', 'preset', 'transfer_scheme', 'density', 'initial_temperature',
                    'tait_gamma', 'tait_B', 'tait_rho0', 'tait_c0', 'tait_p_cav', 'tait_p0', 'tait_viscosity', 'tait_gruneisen', 'tait_variant', 'tait_variant_str',
                    'bulk_viscosity_b1', 'bulk_viscosity_b2',
                    'enable_density_erosion', 'erosion_min_density', 'erosion_min_density_ratio', 'erode_to_fv_grid', 'enable_gas_splitting'
                ];
            }

            const commonErosionFlawsAniso = [
                'enable_strain_erosion', 'erosion_strain',
                'enable_stress_erosion', 'erosion_stress',
                'enable_damage_erosion', 'max_damage',
                'enable_timestep_erosion', 'timestep_erosion_factor',
                'min_volume_ratio', 'max_volume_ratio',
                'enable_cohesive_splitting', 'cohesive_fracture_energy',
                'enable_density_erosion', 'erosion_min_density', 'erosion_min_density_ratio',
                'enable_heterogeneity', 'weibull_modulus', 'weibull_scale', 'weibull_ref_volume', 'weibull_corr_length', 'weibull_seed',
                'enable_anisotropy', 'anisotropy_ratio', 'anisotropy_axis', 'anisotropy_dir_x', 'anisotropy_dir_y', 'anisotropy_dir_z'
            ];

            if (matModelResolved === 'Concrete Damage Plasticity (CDP)') {
                return [
                    'material_model', 'preset', 'transfer_scheme', 'mpm_formulation', 'density', 'youngs_modulus', 'poissons_ratio', 'cdp_f_t0', 'cdp_f_c0', 'cdp_g_f', 'cdp_l_ch',
                    ...commonErosionFlawsAniso
                ];
            }

            if (matModelResolved === 'Hill48 Orthotropic') {
                return [
                    'material_model', 'preset', 'transfer_scheme', 'mpm_formulation', 'density', 'youngs_modulus', 'poissons_ratio', 'hill_F', 'hill_G', 'hill_H', 'hill_L', 'hill_M', 'hill_N', 'hill_sigma_y0',
                    'failure_strain', 'tensile_failure_stress',
                    ...commonErosionFlawsAniso
                ];
            }

            if (matModelResolved === 'Yeoh Hyperelastic') {
                return [
                    'material_model', 'preset', 'transfer_scheme', 'mpm_formulation', 'density', 'yeoh_c10', 'yeoh_c20', 'yeoh_c30', 'k_bulk',
                    'failure_strain', 'tensile_failure_stress',
                    ...commonErosionFlawsAniso
                ];
            }

            if (matModelResolved === 'Mooney-Rivlin Hyperelastic') {
                return [
                    'material_model', 'preset', 'transfer_scheme', 'mpm_formulation', 'density', 'mr_c10', 'mr_c01', 'k_bulk',
                    'failure_strain', 'tensile_failure_stress',
                    ...commonErosionFlawsAniso
                ];
            }

            if (matModelResolved === 'Linear Elastic') {
                return [
                    'material_model', 'preset', 'transfer_scheme', 'mpm_formulation', 'density', 'youngs_modulus', 'poissons_ratio', 'tensile_failure_stress',
                    ...commonErosionFlawsAniso
                ];
            }

            if (matModelResolved === 'Johnson-Cook + Mie-Grüneisen' || matModelResolved === 'Johnson-Cook') {
                return [
                    'material_model', 'preset', 'transfer_scheme', 'smooth_plastic_strain', 'nonlocal_radius', 'enable_crack_splitting', 'mpm_formulation',
                    'density', 'youngs_modulus', 'poissons_ratio',
                    'failure_strain', 'tensile_failure_stress',
                    'jc_A', 'jc_B', 'jc_n', 'jc_C', 'jc_m',
                    'jc_d1', 'jc_d2', 'jc_d3', 'jc_d4', 'jc_d5',
                    'enable_failed_cohesion', 'failed_bulking_limit', 'cohesive_fracture_energy',
                    'T_melt', 'T_room', 'initial_temperature', 'Cp',
                    'mg_gamma0', 'mg_c0', 'mg_s',
                    ...commonErosionFlawsAniso
                ];
            }

            if (matModelResolved === 'Steinberg-Guinan') {
                return [
                    'material_model', 'preset', 'transfer_scheme', 'smooth_plastic_strain', 'nonlocal_radius', 'enable_crack_splitting', 'mpm_formulation',
                    'density', 'youngs_modulus', 'poissons_ratio',
                    'sg_Y0', 'sg_Ymax', 'sg_beta', 'sg_n', 'sg_bp', 'sg_bT',
                    'T_melt', 'T_room', 'initial_temperature', 'Cp',
                    'mg_gamma0', 'mg_c0', 'mg_s',
                    'failure_strain', 'tensile_failure_stress',
                    ...commonErosionFlawsAniso
                ];
            }

            if (matModelResolved === 'RHT Concrete') {
                return [
                    'material_model', 'preset', 'transfer_scheme', 'smooth_plastic_strain', 'enable_crack_splitting', 'mpm_formulation',
                    'density', 'youngs_modulus', 'poissons_ratio',
                    'fc', 'ft', 'G_f', 'moisture_content', 'dif_cap_compression', 'dif_cap_tension',
                    'directional_crack_band', 'nonlocal_radius',
                    'failure_strain', 'tensile_failure_stress',
                    'rht_A', 'rht_N', 'rht_B', 'rht_M', 'rht_Q0', 'rht_BQ', 'rht_D1', 'rht_D2',
                    'rht_f_el_c', 'rht_p_crush', 'rht_p_lock', 'rht_alpha0', 'rht_n_comp', 'rht_betac', 'rht_deltat',
                    ...commonErosionFlawsAniso
                ];
            }

            if (matModelResolved === 'Karagozian & Case (K&C)' || matModelResolved === 'K&C Concrete') {
                const keys = [
                    'material_model', 'preset', 'transfer_scheme', 'smooth_plastic_strain', 'enable_crack_splitting', 'mpm_formulation',
                    'density', 'youngs_modulus', 'poissons_ratio',
                    'fc', 'ft', 'G_f', 'moisture_content', 'dif_cap_compression', 'dif_cap_tension',
                    'directional_crack_band', 'nonlocal_radius',
                    'failure_strain', 'tensile_failure_stress',
                    'kc_auto_generate'
                ];
                if (node.parameters['kc_auto_generate'] === false) {
                    keys.push('kc_a0', 'kc_a1', 'kc_a2', 'kc_a0y', 'kc_a1y', 'kc_a2y', 'kc_a1r', 'kc_a2r', 'kc_b1', 'kc_omega');
                }
                keys.push(...commonErosionFlawsAniso);
                return keys;
            }

            if (matModelResolved === 'CSCM Concrete') {
                return [
                    'material_model', 'preset', 'transfer_scheme', 'smooth_plastic_strain', 'enable_crack_splitting', 'mpm_formulation',
                    'density', 'youngs_modulus', 'poissons_ratio',
                    'fc', 'ft', 'G_f', 'moisture_content', 'dif_cap_compression', 'dif_cap_tension',
                    'directional_crack_band', 'nonlocal_radius',
                    'failure_strain', 'tensile_failure_stress',
                    'cscm_alpha', 'cscm_theta', 'cscm_lambda', 'cscm_beta', 'cscm_R', 'cscm_X0', 'cscm_W', 'cscm_D1', 'cscm_D2',
                    ...commonErosionFlawsAniso
                ];
            }

            if (matModelResolved === 'Crushable Foam' || matModelResolved === 'Deshpande-Fleck Foam') {
                return [
                    'material_model', 'preset', 'transfer_scheme', 'smooth_plastic_strain', 'enable_crack_splitting', 'mpm_formulation',
                    'density', 'youngs_modulus', 'poissons_ratio',
                    'foam_plateau_stress', 'foam_densification_strain', 'foam_alpha', 'foam_hardening',
                    'yield_stress', 'hardening_modulus',
                    'failure_strain', 'tensile_failure_stress',
                    ...commonErosionFlawsAniso
                ];
            }

            if (matModelResolved === 'Johnson-Holmquist JH-2') {
                return [
                    'material_model', 'preset', 'transfer_scheme', 'smooth_plastic_strain', 'enable_crack_splitting', 'mpm_formulation',
                    'density', 'youngs_modulus', 'poissons_ratio',
                    'jh2_sigma_hel', 'jh2_p_hel', 'jh2_t_max',
                    'jh2_A', 'jh2_N', 'jh2_B', 'jh2_M', 'jh2_C',
                    'jh2_D1', 'jh2_D2', 'jh2_K1', 'jh2_K2', 'jh2_K3', 'jh2_beta',
                    'failure_strain', 'tensile_failure_stress',
                    ...commonErosionFlawsAniso
                ];
            }

            if (['Drucker-Prager', 'DruckerPrager', 'Mohr-Coulomb', 'MohrCoulomb', 'Mohr-Coulomb Geotech'].includes(matModelResolved)) {
                return [
                    'material_model', 'preset', 'transfer_scheme', 'smooth_plastic_strain', 'enable_crack_splitting', 'mpm_formulation',
                    'density', 'youngs_modulus', 'poissons_ratio',
                    'dp_cohesion', 'dp_friction_angle', 'dp_dilatancy_angle', 'dp_tensile_cutoff', 'dp_hardening_modulus',
                    'failure_strain', 'tensile_failure_stress',
                    ...commonErosionFlawsAniso
                ];
            }

            if (matModelResolved === 'Geological Cap (MAT_025)' || matModelResolved === 'Geological Cap') {
                return [
                    'material_model', 'preset', 'transfer_scheme', 'smooth_plastic_strain', 'enable_crack_splitting', 'mpm_formulation',
                    'density', 'youngs_modulus', 'poissons_ratio',
                    'dp_cohesion', 'dp_friction_angle', 'dp_dilatancy_angle', 'dp_tensile_cutoff',
                    'cap_X0', 'cap_W', 'cap_D1', 'cap_D2', 'cap_R',
                    'failure_strain', 'tensile_failure_stress',
                    ...commonErosionFlawsAniso
                ];
            }

            if (matModelResolved === 'Hoek-Brown Rock') {
                return [
                    'material_model', 'preset', 'transfer_scheme', 'smooth_plastic_strain', 'enable_crack_splitting', 'mpm_formulation',
                    'density', 'youngs_modulus', 'poissons_ratio',
                    'hb_sigma_ci', 'hb_mi', 'hb_gsi', 'hb_D', 'dp_dilatancy_angle',
                    'failure_strain', 'tensile_failure_stress',
                    ...commonErosionFlawsAniso
                ];
            }

            // Default Hypoelastic
            return [
                'material_model', 'preset', 'transfer_scheme', 'smooth_plastic_strain', 'enable_crack_splitting', 'mpm_formulation',
                'density', 'youngs_modulus', 'poissons_ratio',
                'yield_stress', 'hardening_modulus', 'cs_C', 'cs_P',
                'failure_strain', 'tensile_failure_stress',
                'directional_crack_band', 'nonlocal_radius',
                ...commonErosionFlawsAniso
            ];
        }

        if (node.type === 'Charge1D' || node.type === 'Charge2D' || node.type === 'Charge3D') {
            const shape = node.parameters['charge_shape'] || 'Sphere';
            const extraKeys = (node.type === 'Charge3D') ? ['ppc'] : [];
            if (shape === 'Sphere') {
                return ['target_domain', 'material', 'charge_mass', 'charge_shape', ...extraKeys, 'charge_x', 'charge_y', 'charge_z', 'charge_r', 'charge_radius', 'charge_opacity'].filter(k => k in node.parameters || k === 'material' || k === 'target_domain');
            } else if (shape === 'Cylinder') {
                return ['target_domain', 'material', 'charge_mass', 'charge_shape', ...extraKeys, 'charge_x', 'charge_y', 'charge_z', 'charge_r', 'charge_radius', 'charge_height', 'charge_aspect_ratio', 'charge_rot_x', 'charge_rot_y', 'charge_rot_z', 'charge_opacity'].filter(k => k in node.parameters || k === 'material' || k === 'target_domain');
            } else if (shape === 'Block') {
                return ['target_domain', 'material', 'charge_mass', 'charge_shape', ...extraKeys, 'charge_x', 'charge_y', 'charge_z', 'charge_lx', 'charge_ly', 'charge_lz', 'charge_rot_x', 'charge_rot_y', 'charge_rot_z', 'charge_opacity'].filter(k => k in node.parameters || k === 'material' || k === 'target_domain');
            }
        }

        if (node.type === 'MPMDomain2D') {
            const hasFLIP = node.parameters['velocity_scheme'] === 'FLIP';
            const keys = ['device', 'precision', 'transfer_scheme', 'particle_distribution', 'boundary_filling', 'velocity_scheme', 'space_time_scheme', 'smooth_plastic_strain', 'nonlocal_radius'];
            if (hasFLIP) keys.push('flip_blend');
            keys.push('ppc', 'cfl', 'endtime');
            return keys.filter(k => k in node.parameters || k === 'device' || k === 'nonlocal_radius');
        }

        if (node.type === 'MPMDomain3D') {
            const hasFLIP = node.parameters['velocity_scheme'] === 'FLIP';
            const contactMethod = node.parameters['contact_method'] || 'Single-Velocity';
            const isBardenhagen = contactMethod.includes('Bardenhagen') || contactMethod.includes('Multi-Velocity');
            const isDemPrimary = contactMethod.includes('DEM') || contactMethod.includes('Discrete Element');
            const hasDemToggle = parseParamBool(node.parameters['enable_dem_contact'], false);

            const keys = ['device', 'transfer_scheme', 'particle_distribution', 'boundary_filling', 'velocity_scheme', 'space_time_scheme', 'smooth_plastic_strain', 'nonlocal_radius', 'enable_crack_splitting', 'mpm_formulation', 'contact_method'];
            if (isBardenhagen) {
                keys.push('bardenhagen_grouping_policy', 'bardenhagen_initial_tie');
            }
            keys.push('enable_impact_welding', 'enable_frictional_heating', 'enable_thermal_conduction');

            if (isBardenhagen) {
                keys.push('dem_friction', 'dem_restitution', 'enable_dem_contact');
                if (hasDemToggle) {
                    keys.push('dem_contact_mode', 'dem_velocity_threshold', 'dem_contact_scale');
                }
            } else if (isDemPrimary) {
                keys.push('dem_contact_mode', 'dem_velocity_threshold', 'dem_friction', 'dem_restitution', 'dem_contact_scale');
            } else {
                // Single-Velocity
                keys.push('enable_dem_contact');
                if (hasDemToggle) {
                    keys.push('dem_contact_mode', 'dem_velocity_threshold', 'dem_friction', 'dem_restitution', 'dem_contact_scale');
                }
            }

            if (hasFLIP) keys.push('flip_blend');
            keys.push('ppc', 'cfl', 'endtime');
            return keys.filter(k => k in node.parameters || k === 'bardenhagen_grouping_policy' || k === 'bardenhagen_initial_tie' || k === 'enable_crack_splitting' || k === 'mpm_formulation' || k === 'nonlocal_radius');
        }

        if (node.type === 'SPHDomain3D') {
            const hasGasSplit = parseParamBool(node.parameters['enable_gas_splitting'], false);
            const hasHydroInit = parseParamBool(node.parameters['enable_hydrostatic_init'], false);
            const hasDtErode = parseParamBool(node.parameters['enable_timestep_erosion'], false);
            const keys = [
                'device', 'precision', 'connected_detonators',
                'ale_mode', 'kernel_type', 'flux_scheme', 'gradient_correction', 'time_integrator',
                'ppc', 'particle_spacing', 'particle_distribution', 'boundary_filling',
                'h_factor', 'h_min_ratio', 'h_max_ratio',
                'ale_shift_coeff', 'gamma_stab', 'av_alpha', 'av_beta',
                'contact_friction', 'contact_stiffness',
                'enable_frictional_heating', 'enable_thermal_conduction', 'thermal_diffusivity',
                'enable_timestep_erosion'
            ];
            if (hasDtErode) {
                keys.push('timestep_erosion_factor');
            }
            keys.push('enable_gas_splitting');
            if (hasGasSplit) {
                keys.push('split_ratio', 'split_capacity_factor', 'max_split_level');
            }
            keys.push('enable_hydrostatic_init');
            if (hasHydroInit) {
                keys.push('ambient_pressure', 'hydrostatic_surface_z');
            }
            keys.push(
                'gravity_x', 'gravity_y', 'gravity_z',
                'bc_x_min', 'bc_x_max', 'bc_y_min', 'bc_y_max', 'bc_z_min', 'bc_z_max',
                'morton_sort_interval', 'cfl', 'endtime'
            );
            return keys.filter(k => k in node.parameters || k === 'connected_detonators' || k === 'device' || k === 'precision' || k === 'ale_mode');
        }

        if (node.type === 'MPMObject2D') {
            const shape = node.parameters['shape_type'] || 'Rectangle';
            const geomKeys = shape === 'Circle'
                ? ['pos_x', 'pos_y', 'radius']
                : ['pos_x', 'pos_y', 'size_x', 'size_y'];
            return ['target_domain', 'material', 'shape_type', 'particle_distribution', 'boundary_filling', 'ppc', ...geomKeys, 'vel_x', 'vel_y', 'angular_vel'].filter(k => k in node.parameters || k === 'material' || k === 'target_domain');
        }

        if (node.type === 'MPMObject3D' || node.type === 'SPHObject3D') {
            const shape = node.parameters['shape_type'] || 'Box';
            const curState = this.stateManager.getCurrentState();
            const hasSphModel = node.type === 'SPHObject3D' || Boolean(curState?.nodes.some(n => n.type === 'SPHDomain3D'));
            const sphExtra = hasSphModel ? ['ale_mode_override', 'is_rigid', 'is_fixed'] : [];
            if (shape === 'Box') {
                return ['target_domain', 'material', 'velocity_group', ...sphExtra, 'shape_type', 'particle_distribution', 'boundary_filling', 'ppc', 'pos_x', 'pos_y', 'pos_z', 'rot_x', 'rot_y', 'rot_z', 'size_x', 'size_y', 'size_z', 'vel_x', 'vel_y', 'vel_z', 'angular_vel_x', 'angular_vel_y', 'angular_vel_z'].filter(k => k in node.parameters || k === 'material' || k === 'velocity_group' || k === 'target_domain');
            } else if (shape === 'Sphere') {
                return ['target_domain', 'material', 'velocity_group', ...sphExtra, 'shape_type', 'particle_distribution', 'boundary_filling', 'ppc', 'pos_x', 'pos_y', 'pos_z', 'radius', 'inner_radius', 'vel_x', 'vel_y', 'vel_z', 'angular_vel_x', 'angular_vel_y', 'angular_vel_z'].filter(k => k in node.parameters || k === 'material' || k === 'velocity_group' || k === 'target_domain');
            } else if (shape === 'Cylinder') {
                return ['target_domain', 'material', 'velocity_group', ...sphExtra, 'shape_type', 'particle_distribution', 'boundary_filling', 'ppc', 'pos_x', 'pos_y', 'pos_z', 'rot_x', 'rot_y', 'rot_z', 'radius', 'inner_radius', 'height', 'vel_x', 'vel_y', 'vel_z', 'angular_vel_x', 'angular_vel_y', 'angular_vel_z'].filter(k => k in node.parameters || k === 'material' || k === 'velocity_group' || k === 'target_domain');
            } else if (shape === 'STL') {
                return ['target_domain', 'material', 'velocity_group', ...sphExtra, 'shape_type', 'particle_distribution', 'boundary_filling', 'ppc', 'voxelization_method', 'stl_file', 'origin_mode', 'scale_x', 'scale_y', 'scale_z', 'pos_x', 'pos_y', 'pos_z', 'rot_x', 'rot_y', 'rot_z', 'vel_x', 'vel_y', 'vel_z', 'angular_vel_x', 'angular_vel_y', 'angular_vel_z'].filter(k => k in node.parameters || k === 'material' || k === 'velocity_group' || k === 'target_domain' || k === 'origin_mode');
            }
        }

        if (node.type === 'MPMContactCoupler3D') {
            return ['target_domain', 'coupler_mode', 'coupler_group_tag'];
        }

        if (node.type === 'FEMDomain3D') {
            const alwaysShow = new Set([
                'device', 'precision', 'cfl', 'endtime',
                'element_topology', 'voxel_size',
                'contact_search_method', 'pinball_radius_scale', 'erode_to_pinballs', 'crack_open_erosion_ratio',
                'contact_penalty_scale', 'contact_damping', 'friction_static', 'friction_kinetic',
                'merge_coincident_nodes', 'node_merge_tolerance',
                'bc_x_min', 'bc_x_max', 'bc_y_min', 'bc_y_max', 'bc_z_min', 'bc_z_max'
            ]);
            return [
                'device', 'precision', 'connected_detonators', 'cfl', 'endtime',
                'element_topology', 'voxel_size',
                'hourglass_model', 'hourglass_coeff',
                'bulk_viscosity_b1', 'bulk_viscosity_b2',
                'merge_coincident_nodes', 'node_merge_tolerance',
                'enable_directional_crack_band', 'enable_nonlocal_damage',
                'debris_velocity_smoothing', 'debris_clumping', 'debris_max_clump_size', 'random_seed',
                'rebar_formulation', 'convert_failed_elements_to_mpm', 'mpm_particles_per_failed_element',
                'contact_search_method', 'pinball_radius_scale', 'erode_to_pinballs', 'crack_open_erosion_ratio',
                'contact_penalty_scale', 'contact_damping', 'friction_static', 'friction_kinetic',
                'bc_x_min', 'bc_x_max', 'bc_y_min', 'bc_y_max', 'bc_z_min', 'bc_z_max'
            ].filter(k => alwaysShow.has(k) || k in node.parameters);
        }

        if (node.type === 'FEMObject3D') {
            const shape = node.parameters['shape_type'] || 'Box';
            const ensureTransformKeys = (k: string) =>
                k in node.parameters || k === 'origin_mode' || k === 'element_topology' || k === 'voxel_size' || k === 'rot_x' || k === 'rot_y' || k === 'rot_z' || k === 'erosion_source';
            let geomKeys: string[];
            if (shape === 'Box' || shape === 'Plate') {
                geomKeys = ['shape_type', 'element_topology', 'origin_mode', 'boundary_condition', 'pos_x', 'pos_y', 'pos_z', 'rot_x', 'rot_y', 'rot_z', 'size_x', 'size_y', 'size_z', 'nx', 'ny', 'nz', 'voxel_size', 'vel_x', 'vel_y', 'vel_z', 'angular_vel_x', 'angular_vel_y', 'angular_vel_z'].filter(ensureTransformKeys);
            } else if (shape === 'Cylinder') {
                geomKeys = ['shape_type', 'element_topology', 'origin_mode', 'boundary_condition', 'pos_x', 'pos_y', 'pos_z', 'rot_x', 'rot_y', 'rot_z', 'radius', 'inner_radius', 'height', 'nx', 'ny', 'nz', 'voxel_size', 'vel_x', 'vel_y', 'vel_z', 'angular_vel_x', 'angular_vel_y', 'angular_vel_z'].filter(ensureTransformKeys);
            } else if (shape === 'Sphere') {
                geomKeys = ['shape_type', 'element_topology', 'origin_mode', 'boundary_condition', 'pos_x', 'pos_y', 'pos_z', 'radius', 'inner_radius', 'nx', 'voxel_size', 'vel_x', 'vel_y', 'vel_z', 'angular_vel_x', 'angular_vel_y', 'angular_vel_z'].filter(ensureTransformKeys);
            } else if (shape === 'STL') {
                geomKeys = ['shape_type', 'element_topology', 'stl_file', 'origin_mode', 'boundary_condition', 'scale_x', 'scale_y', 'scale_z', 'pos_x', 'pos_y', 'pos_z', 'rot_x', 'rot_y', 'rot_z', 'nx', 'ny', 'nz', 'voxel_size', 'vel_x', 'vel_y', 'vel_z', 'angular_vel_x', 'angular_vel_y', 'angular_vel_z'].filter(ensureTransformKeys);
            } else {
                geomKeys = ['shape_type', 'boundary_condition', 'k_file', 'scale_factor', 'pos_x', 'pos_y', 'pos_z', 'rot_x', 'rot_y', 'rot_z', 'vel_x', 'vel_y', 'vel_z', 'angular_vel_x', 'angular_vel_y', 'angular_vel_z'].filter(k => k in node.parameters || k === 'rot_x' || k === 'rot_y' || k === 'rot_z');
            }
            const erosionKeys: string[] = ['erosion_source'];
            if (node.parameters['erosion_source'] === 'Override Object') {
                erosionKeys.push('enable_strain_erosion');
                if (node.parameters['enable_strain_erosion'] === true) erosionKeys.push('erosion_strain');
                erosionKeys.push('enable_stress_erosion');
                if (node.parameters['enable_stress_erosion'] === true) erosionKeys.push('erosion_stress');
                erosionKeys.push('enable_damage_erosion');
                if (node.parameters['enable_damage_erosion'] === true) erosionKeys.push('max_damage');
                erosionKeys.push('enable_timestep_erosion');
                if (node.parameters['enable_timestep_erosion'] === true) erosionKeys.push('timestep_erosion_factor');
                erosionKeys.push('min_volume_ratio', 'max_volume_ratio');
                erosionKeys.push('enable_cohesive_splitting');
                if (node.parameters['enable_cohesive_splitting'] === true) erosionKeys.push('cohesive_fracture_energy');
            }
            return [...geomKeys, ...erosionKeys];
        }

        if (node.type === 'FEMBeam3D' || node.type === 'FEMRebar3D') {
            return [
                'target_domain', 'material',
                'node1_x', 'node1_y', 'node1_z', 'node2_x', 'node2_y', 'node2_z',
                'radius', 'diameter', 'cross_section_area', 'failure_strain'
            ].filter(k => k in node.parameters);
        }

        if (node.type === 'FEMFSICoupler3D') {
            return [
                'cfl', 'endtime', 'coupling_scheme', 'pressure_integration',
                'uncovering_method', 'erosion_venting', 'vacuum_density', 'vacuum_pressure'
            ].filter(k => k in node.parameters);
        }

        if (node.type === 'FSICoupler2D' || node.type === 'FSICoupler3D') {
            return [
                'cfl', 'endtime', 'coupling_interval', 'coupling_scheme', 'interpolation_scheme', 'fsi_substeps',
                'structure_motion_type', 'structure_mass', 'structure_stiffness', 'structure_damping',
                'structure_init_pos', 'structure_init_vel',
                'enable_density_erosion', 'erosion_min_density', 'erosion_min_density_ratio', 'erode_to_fv_grid'
            ].filter(k => k in node.parameters || k === 'enable_density_erosion' || k === 'erosion_min_density' || k === 'erosion_min_density_ratio' || k === 'erode_to_fv_grid');
        }

        if (node.type === 'CFDSolver' || node.type === 'CFDSolver2D' || node.type === 'CFDSolver3D') {
            const keys = [
                'domain_mesh', 'ambient_air_material', 'explosive_charge',
                'init_mode', 'device', 'precision', 'cfl', 'endtime',
                'space_time_scheme', 'flux_scheme', 'slope_limiter', 'time_scheme',
                'telemetry_mode', 'telemetry_interval_ms', 'enable_gauges', 'enable_vtk'
            ];
            if (node.type === 'CFDSolver2D') {
                keys.push('mesh_type');
                const mt = String(node.parameters['mesh_type'] || 'uniform').toLowerCase();
                if (mt === 'amr') {
                    keys.push('amr_max_levels', 'amr_tile_size', 'amr_threshold', 'amr_coarsen_ratio');
                }
            }
            return keys.filter(k =>
                k in node.parameters ||
                k === 'space_time_scheme' ||
                k === 'domain_mesh' ||
                k === 'ambient_air_material' ||
                k === 'explosive_charge' ||
                (node.type === 'CFDSolver2D' && k === 'mesh_type')
            );
        }

        if (node.type === 'Obstacle') {
            const isDestructible = parseParamBool(node.parameters['is_destructible'], false);
            const keys = ['r1', 'r2', 'z1', 'z2', 'is_destructible'];
            if (isDestructible) {
                keys.push('yield_stress', 'rho');
            }
            return keys.filter(k => k in node.parameters || k === 'is_destructible');
        }

        if (node.type === 'DetonatorLocation' || node.type === 'DetonatorLocation3D' || node.type === 'TriggerLocation' || node.type === 'TriggerLocation3D') {
            const is3D = node.type === 'DetonatorLocation3D' || node.type === 'TriggerLocation3D';
            const keys = is3D
                ? ['target_domain', 'detonator_x', 'detonator_y', 'detonator_z', 'detonator_radius', 'time_delay', 'track_mpm_velocity', 'detonator_time']
                : ['target_domain', 'detonator_r', 'detonator_z', 'detonator_radius', 'time_delay', 'track_mpm_velocity', 'detonator_time'];
            return keys.filter(k => k in node.parameters || k === 'target_domain' || k === 'detonator_radius' || k === 'time_delay' || k === 'track_mpm_velocity');
        }

        if (node.type === 'RemapNode' || node.type === 'Remap1DTo2DNode' || node.type === 'Remap1DTo3DNode' || node.type === 'Remap2DTo3DNode' || node.type === 'Remap3DTo3DNode') {
            const is3D = node.type === 'Remap1DTo3DNode' || node.type === 'Remap2DTo3DNode' || node.type === 'Remap3DTo3DNode';
            const keys = is3D
                ? ['source_model_id', 'target_solver', 'explosive_x', 'explosive_y', 'explosive_z', 'remap_radius']
                : ['source_model_id', 'target_solver', 'explosive_r', 'explosive_z', 'remap_radius'];
            return keys.filter(k => k in node.parameters || k === 'source_model_id' || k === 'target_solver');
        }

        if (node.type === 'VirtualGauges') {
            const gaugeQtyKeys = ['qty_pressure', 'qty_density', 'qty_velocity', 'qty_energy', 'qty_reacted', 'qty_unreacted', 'qty_air', 'qty_overpressure', 'qty_impulse', 'qty_temperature', 'qty_afterburn_rate', 'qty_fuel_density'];
            for (const qk of gaugeQtyKeys) {
                if (!(qk in node.parameters)) {
                    node.parameters[qk] = true;
                }
            }
            return [
                'enable_gauges', 'source_mode', 'external_file_path', 'external_file_format', 'sampling_stride_steps',
                'telemetry_channel', 'export_ascii', 'export_binary', 'export_hdf5',
                'ascii_delimiter', 'ascii_precision', 'include_header', 'output_dir', 'custom_filename',
                'qty_pressure', 'qty_density', 'qty_velocity', 'qty_energy', 'qty_reacted', 'qty_unreacted', 'qty_air', 'qty_overpressure', 'qty_impulse',
                'qty_temperature', 'qty_afterburn_rate', 'qty_fuel_density'
            ].filter(k => k in node.parameters);
        }

        if (node.type === 'VTKOutput') {
            const vtkQtyKeys = [
                'qty_pressure', 'qty_density', 'qty_velocity', 'qty_energy', 'qty_reacted', 'qty_unreacted', 'qty_air', 'qty_overpressure', 'qty_impulse', 'qty_temperature', 'qty_afterburn_rate', 'qty_fuel_density',
                'qty_fem_stress', 'qty_fem_strain', 'qty_fem_pressure', 'qty_fem_temp', 'qty_fem_damage', 'qty_fem_vel', 'qty_fem_disp',
                'qty_mpm_stress', 'qty_mpm_strain', 'qty_mpm_damage', 'qty_mpm_pressure', 'qty_mpm_material_id', 'qty_mpm_object_id', 'qty_mpm_particle_density', 'qty_mpm_failed', 'qty_mpm_melted', 'qty_mpm_jacobian', 'qty_mpm_temp', 'qty_mpm_vel'
            ];
            for (const qk of vtkQtyKeys) {
                if (!(qk in node.parameters)) {
                    node.parameters[qk] = true;
                }
            }
            const state = this.stateManager.getCurrentState();
            const is3D = state ? state.nodes.some(n => n.type === 'CFDSolver3D' || isDomainMesh3DNode(n.type) || n.type === 'Telemetry3DViewport' || n.type === 'MPMDomain3D' || n.type === 'SPHDomain3D' || n.type === 'FEMDomain3D' || n.type === 'MarineHarbourDomain' || n.type === 'FSICoupler3D' || n.type === 'FEMFSICoupler3D') : true;
            const hasFem = state ? state.nodes.some(n =>
                n.type === 'FEMDomain3D' || n.type === 'FEMObject3D' || n.type === 'LSDynaImporter3D' ||
                n.type === 'FEMBeam3D' || n.type === 'FEMRebar3D' || n.type === 'FEMFSICoupler3D' ||
                (n.type === 'MarineHarbourDomain' && !['Pure_FV', 'Full_Domain_MPM', 'Local_Crater_MPM'].includes(n.parameters?.seabed_mesh_type))
            ) : false;
            const hasMpm = state ? state.nodes.some(n =>
                n.type === 'MPMDomain3D' || n.type === 'MPMObject3D' || n.type === 'SPHDomain3D' || n.type === 'SPHObject3D' || n.type === 'MPMDomain2D' || n.type === 'MPMObject2D' ||
                n.type === 'FSICoupler2D' || n.type === 'FSICoupler3D' ||
                (n.type === 'FEMDomain3D' && parseParamBool(n.parameters?.convert_failed_elements_to_mpm, false)) ||
                (n.type === 'MarineHarbourDomain' && (n.parameters?.water_discretization_mode !== 'Pure_FV' || ['Hybrid_MPM_Crater_FEM_FarField', 'Full_Domain_MPM', 'Local_Crater_MPM'].includes(n.parameters?.seabed_mesh_type)))
            ) : false;
            const hasObstacles = state ? state.nodes.some(n => n.type === 'STLGeometry' || n.type === 'PrimitiveGeometry3D' || n.type === 'Obstacle3D' || n.type === 'Obstacle') : true;

            const keys: string[] = [
                'trigger_type', 'step_interval', 'time_interval', 'vtk_format', 'compression_level', 'float_precision', 'mpm_topology', 'custom_filename', 'vtk_dir', 'export_pvd'
            ];
            if (!is3D) {
                keys.push('export_cfd_2d');
            } else {
                keys.push('export_slices', 'export_volumes');
                if (hasObstacles) {
                    keys.push('export_obstacles', 'export_stl_faces');
                    if (node.parameters['export_stl_faces'] !== false) {
                        keys.push('stl_outside_domain');
                    }
                    keys.push('tessellate_stl_faces');
                    if (node.parameters['tessellate_stl_faces'] === true) keys.push('tessellation_max_edge');
                }
                keys.push('volume_stride', 'slice_stride', 'roi_enabled', 'roi_xmin', 'roi_xmax', 'roi_ymin', 'roi_ymax', 'roi_zmin', 'roi_zmax');
            }
            if (hasFem) keys.push('export_fem');
            if (hasMpm) {
                keys.push('export_mpm', 'export_mpm_density_grid');
            }

            keys.push(
                'qty_pressure', 'qty_density', 'qty_velocity', 'qty_energy', 'qty_reacted', 'qty_unreacted', 'qty_air', 'qty_overpressure', 'qty_impulse',
                'qty_temperature', 'qty_afterburn_rate', 'qty_fuel_density'
            );
            if (hasFem) {
                keys.push('qty_fem_stress', 'qty_fem_strain', 'qty_fem_pressure', 'qty_fem_temp', 'qty_fem_damage', 'qty_fem_vel', 'qty_fem_disp');
            }
            if (hasMpm) {
                keys.push('qty_mpm_stress', 'qty_mpm_strain', 'qty_mpm_damage', 'qty_mpm_pressure', 'qty_mpm_material_id', 'qty_mpm_object_id', 'qty_mpm_particle_density', 'qty_mpm_failed', 'qty_mpm_melted', 'qty_mpm_jacobian', 'qty_mpm_temp', 'qty_mpm_vel');
            }
            return keys.filter(k => k in node.parameters);
        }

        if (node.type === 'Telemetry3DViewport') {
            return [
                'viewport_refresh_rate',
                'colormap',
                'opacity',
                'representation_mode',
                'auto_range',
                'show_color_bar',
                'show_gauges',
                'show_stl',
                'show_grid',
                'showMPMParticles',
                'mpmParticleDiameter',
                'mpmParticleSize',
                'mpmParticleQuantity',
                'mpmParticleColormap',
                'mpmParticleOpacity',
                'mpmParticleAutoScale',
                'mpmParticleLogScale',
                'mpmParticleMinVal',
                'mpmParticleMaxVal',
                'showFEMMesh',
                'femSolid',
                'femWireframe',
                'femQuantity',
                'femColormap',
                'femOpacity',
                'showRebar',
                'showBeams'
            ].filter(k => k in node.parameters);
        }

        if (node.type === 'DomainMesh' || isDomainMesh2DNode(node.type) || isDomainMesh3DNode(node.type)) {
            const dim = node.parameters['dimension'] || (isDomainMesh3DNode(node.type) ? '3D' : (isDomainMesh2DNode(node.type) ? '2D' : '1D'));
            if (dim === '1D') {
                return ['domain_radius', 'cell_size', 'left_bc', 'right_bc'].filter(k => k in node.parameters);
            } else if (dim === '2D') {
                return ['dimension', 'coordinate_system', 'nx', 'ny', 'min_r', 'max_r', 'min_z', 'max_z', 'cell_size', 'bc_r_min', 'bc_r_max', 'bc_z_min', 'bc_z_max', 'x_min_bc', 'x_max_bc', 'y_min_bc', 'y_max_bc'].filter(k => k in node.parameters);
            } else {
                return [
                    'dimension', 'coordinate_system',
                    'xmin', 'xmax', 'ymin', 'ymax', 'zmin', 'zmax',
                    'x_min', 'x_max', 'y_min', 'y_max', 'z_min', 'z_max',
                    'cell_size', 'nx', 'ny', 'nz',
                    'bc_x_min', 'bc_x_max', 'bc_y_min', 'bc_y_max', 'bc_z_min', 'bc_z_max',
                    'x_min_bc', 'x_max_bc', 'y_min_bc', 'y_max_bc', 'z_min_bc', 'z_max_bc'
                ].filter(k => k in node.parameters);
            }
        }

        if (node.type === 'STLGeometry') {
            return ['stl_file', 'geometry_hash', 'voxelization_method', 'origin_mode', 'scale_x', 'scale_y', 'scale_z', 'pos_x', 'pos_y', 'pos_z', 'rot_x', 'rot_y', 'rot_z'].filter(k => k in node.parameters || k === 'origin_mode');
        }

        return Object.keys(node.parameters).filter(k => k !== 'slices' && k !== 'gauges' && k !== 'visible' && k !== 'hidden');
    }

    private getVisibleParameterKeys(node: Node): string[] {
        let keys = this.getRawVisibleParameterKeys(node);

        // In coupled simulations, the Coupler node is the single source of truth for CFL and endtime.
        // Suppress redundant CFL/endtime fields on sub-domain nodes.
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
        if (isCoupledModel && (node.type === 'CFDSolver' || node.type === 'CFDSolver2D' || node.type === 'CFDSolver3D' || node.type === 'MPMDomain2D' || node.type === 'MPMDomain3D' || node.type === 'FEMDomain3D')) {
            keys = keys.filter(k => k !== 'cfl' && k !== 'endtime');
        }

        return keys;
    }

    private groupParameters(node: Node): { id: string; title: string; params: { key: string; value: any }[] }[] {
        const state = this.stateManager.getCurrentState();
        const is3D = state ? state.nodes.some(n => n.type === 'CFDSolver3D' || isDomainMesh3DNode(n.type) || n.type === 'Telemetry3DViewport' || n.type === 'MPMDomain3D' || n.type === 'SPHDomain3D' || n.type === 'FEMDomain3D' || n.type === 'MarineHarbourDomain') : true;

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
        const visibleKeys = this.getVisibleParameterKeys(node).filter(k => !shouldSkipNodeParameter(k, node.type, node.parameters, is3D, ctx));
        const groups: { id: string; title: string; params: { key: string; value: any }[] }[] = [];
        const assignedKeys = new Set<string>();

        const addGroup = (id: string, title: string, keys: string[]) => {
            const valid = keys.filter(k => visibleKeys.includes(k) && !assignedKeys.has(k) && (node.parameters[k] !== undefined || k === 'space_time_scheme' || k === 'origin_mode' || k === 'afterburn_enabled' || k.startsWith('afterburn_') || k === 'ambient_air_material' || k === 'explosive_charge' || k === 'target_domain' || k === 'ambient_air_target' || k === 'source_model_id' || k === 'target_solver' || k === 'seawater_material' || k === 'water_material' || k === 'seabed_foundation' || k === 'connected_detonators' || k === 'water_target'));
            if (valid.length > 0) {
                valid.forEach(k => assignedKeys.add(k));
                groups.push({
                    id,
                    title,
                    params: valid.map(k => {
                        let val = node.parameters[k];
                        if (k === 'origin_mode' && val === undefined) {
                            val = 'CAD Origin';
                        }
                        if (k === 'afterburn_enabled' && val === undefined) {
                            const p = node.parameters['preset'];
                            val = node.parameters['afterburn_enabled'] = (p && MPM_MATERIAL_PRESETS[p]?.afterburn_enabled !== undefined) ? MPM_MATERIAL_PRESETS[p].afterburn_enabled : false;
                        } else if (k.startsWith('afterburn_') && val === undefined) {
                            const p = node.parameters['preset'];
                            val = node.parameters[k] = (p && (MPM_MATERIAL_PRESETS[p] as any)?.[k] !== undefined) ? (MPM_MATERIAL_PRESETS[p] as any)[k] : ((NODE_DEFAULT_PARAMETERS['Material'] as any)?.[k] ?? 0);
                        }
                        if ((k === 'ambient_air_material' || k === 'explosive_charge' || k === 'target_domain' || k === 'ambient_air_target' || k === 'source_model_id' || k === 'target_solver' || k === 'seawater_material' || k === 'water_material' || k === 'seabed_foundation' || k === 'connected_detonators' || k === 'water_target') && (val === undefined || val === null)) {
                            val = node.parameters[k] = '';
                        }
                        if (k === 'space_time_scheme' && (node.type === 'CFDSolver' || node.type === 'CFDSolver2D' || node.type === 'CFDSolver3D')) {
                            if (!val) {
                                const so = Number(node.parameters['spatial_order'] ?? 2);
                                const to = Number(node.parameters['temporal_order'] ?? 4);
                                if (so === 2 && (to === 5 || to === 2)) val = 'ADER-2 (2nd-Order Space/Time)';
                                else if (so === 3 && (to === 6 || to === 3)) val = 'ADER-3 (3rd-Order Space/Time)';
                                else val = 'MUSCL-Hancock (2nd-Order Space/Time)';
                            }
                        }
                        return { key: k, value: val };
                    })
                });
            }
        };

        if (node.type === 'Telemetry3DViewport') {
            addGroup('vp_general', 'Viewport Refresh & Legend', ['viewport_refresh_rate', 'show_color_bar', 'show_grid']);
            addGroup('vp_rendering', 'Global Representation & Palette', ['colormap', 'opacity', 'representation_mode', 'auto_range']);
            addGroup('vp_mpm', ctx.hasSPH ? 'γ-SPH Particle Point Cloud' : 'MPM Particle Point Cloud', ['showMPMParticles', 'mpmParticleDiameter', 'mpmParticleSize', 'mpmParticleQuantity', 'mpmParticleColormap', 'mpmParticleOpacity', 'mpmParticleAutoScale', 'mpmParticleLogScale', 'mpmParticleMinVal', 'mpmParticleMaxVal']);
            addGroup('vp_fem', 'FEM Solid & Structural Mesh', ['showFEMMesh', 'femSolid', 'femWireframe', 'femQuantity', 'femColormap', 'femOpacity', 'showRebar', 'showBeams']);
            addGroup('vp_overlays', 'Mesh & Gauge Overlays', ['show_gauges', 'show_stl']);
            return groups;
        }

        if (node.type === 'Material') {
            const matModel = node.parameters['material_model'] || 'Hypoelastic';
            const isEnergetic = ['JWL Programmed Burn', 'Lee-Tarver Ignition & Growth', 'CREST Reactive Burn', 'Davis Reactive Burn'].includes(matModel);

            if (isEnergetic) {
                const solidModel = node.parameters['solid_model'] || (matModel.includes('CREST') || matModel.includes('Davis') ? 'Davis Solid Reactant' : 'Mie-Grüneisen Shock Reactant');
                const burnModel = node.parameters['burn_model'] || (matModel === 'Lee-Tarver Ignition & Growth' ? 'Lee-Tarver 3-Stage ODE' : (matModel === 'CREST Reactive Burn' ? 'CREST Shock Entropy Kinetics' : 'Programmed Wavefront Burn'));
                const prodModel = node.parameters['product_model'] || (matModel.includes('CREST') || matModel.includes('Davis') ? 'Davis Detonation Product' : 'JWL Product Gas');

                let solidShort = solidModel.includes('Davis') ? 'Davis Solid' : 'Mie-Grüneisen';
                let burnShort = burnModel.includes('Lee-Tarver') ? 'Lee-Tarver ODE' : (burnModel.includes('CREST') ? 'CREST Kinetics' : 'Wavefront Burn');
                let prodShort = prodModel.includes('Davis') ? 'Davis Gas' : 'JWL Gas';

                addGroup('mat_arch', 'Three-Pillar Architecture & Presets', [
                    'material_model', 'preset', 'transfer_scheme',
                    'solid_model', 'burn_model', 'product_model'
                ]);

                addGroup('mat_solid', `Pillar 1: Solid Reactant EOS [${solidShort}]`, [
                    'density', 'youngs_modulus', 'poissons_ratio', 'yield_stress', 'initial_temperature',
                    'mg_c0', 'mg_s', 'mg_gamma0',
                    'jwlr_A', 'jwlr_B', 'jwlr_R1', 'jwlr_R2', 'jwlr_omega', 'jwlr_Cv', 'jwlr_T0', 'mixture_rule',
                    'davis_c0', 'davis_s1', 'davis_gamma0', 'davis_cv', 'davis_t0', 'davis_rho0'
                ]);

                addGroup('mat_burn', `Pillar 2: Reaction Kinetics [${burnShort}]`, [
                    'det_vel', 'detonation_energy', 'burn_zone_cells', 'tau_burn_min',
                    'lt_I', 'lt_a', 'lt_b', 'lt_x', 'lt_F_ig_max', 'lt_G1', 'lt_c', 'lt_d', 'lt_y', 'lt_F_G1_max', 'lt_G2', 'lt_e', 'lt_g', 'lt_z', 'lt_F_G2_min',
                    'crest_b1', 'crest_c1', 'crest_m1', 'crest_b2', 'crest_c2', 'crest_c3', 'crest_m2', 'crest_s0', 'crest_s_threshold', 'crest_awe_K0s', 'crest_awe_A1', 'crest_awe_A2', 'crest_awe_A3', 'crest_awe_B1', 'crest_awe_B2', 'crest_awe_B3', 'crest_awe_fc', 'crest_awe_delta', 'crest_awe_Gamma1', 'crest_awe_Gamma2', 'crest_awe_gamma00', 'crest_awe_m', 'crest_awe_c0', 'crest_awe_c1', 'crest_awe_c2', 'crest_awe_c3', 'crest_awe_c6', 'crest_awe_c8', 'crest_awe_c9', 'crest_awe_c10', 'crest_awe_c11', 'crest_awe_c12', 'crest_awe_c13'
                ]);

                addGroup('mat_prod', `Pillar 3: Detonation Products EOS [${prodShort}]`, [
                    'jwl_A', 'jwl_B', 'jwl_R1', 'jwl_R2', 'jwl_omega',
                    'davis_a', 'davis_b', 'davis_k', 'davis_vc', 'davis_pc', 'davis_q_det'
                ]);

                addGroup('mat_afterburn', 'Pillar 4: Afterburn & Aerobic Combustion [FV Only]', [
                    'afterburn_enabled', 'afterburn_energy', 'afterburn_fuel_fraction', 'afterburn_stoich_ratio',
                    'afterburn_ignition_temp', 'afterburn_tau_chem', 'afterburn_c_edc', 'afterburn_tau_expansion',
                    'afterburn_ambient_o2_fraction'
                ]);

                addGroup('mat_erosion', 'Low-Density Particle Erosion & FV Handoff [MPM · FV]', [
                    'enable_density_erosion', 'erosion_min_density', 'erosion_min_density_ratio', 'erode_to_fv_grid'
                ]);

                return groups;
            }

            if (matModel === 'Ideal Gas') {
                addGroup('mat_ambient', 'Atmospheric & Ambient EOS', [
                    'ambient_air_target',
                    'material_model', 'preset',
                    'density', 'atm_pressure', 'atm_temperature', 'initial_temperature', 'gamma', 'ideal_R'
                ]);
                return groups;
            }

            if (matModel === 'JWL Detonation Gas') {
                addGroup('mat_jwl', 'High-Explosive & JWL EOS', [
                    'material_model', 'preset',
                    'composition', 'rho', 'detonation_energy', 'det_vel', 'initial_temperature',
                    'jwl_A', 'jwl_B', 'jwl_R1', 'jwl_R2', 'jwl_omega'
                ]);
                addGroup('mat_afterburn', 'Afterburn & Aerobic Combustion [FV Only]', [
                    'afterburn_enabled', 'afterburn_energy', 'afterburn_fuel_fraction', 'afterburn_stoich_ratio',
                    'afterburn_ignition_temp', 'afterburn_tau_chem', 'afterburn_c_edc', 'afterburn_tau_expansion',
                    'afterburn_ambient_o2_fraction'
                ]);
                return groups;
            }

            if (matModel === 'Ideal Gas Charge') {
                addGroup('mat_idealgas', 'Ideal Gas Blast EOS', [
                    'material_model', 'preset',
                    'composition', 'ideal_rho_0', 'ideal_e_0', 'initial_temperature', 'ideal_gamma', 'ideal_R'
                ]);
                return groups;
            }

            const isErosionKey = (k: string) =>
                k.includes('erosion') || k === 'erode_to_fv_grid' || k === 'max_damage' || k === 'min_volume_ratio' || k === 'max_volume_ratio' || k === 'enable_cohesive_splitting' || k === 'cohesive_fracture_energy';

            if (matModel === 'Tait Water') {
                addGroup('mat_law', 'Constitutive Law & Presets', ['material_model', 'preset', 'transfer_scheme']);
                addGroup('mat_tait', 'Modified Tait Fluid EOS', [
                    'density', 'initial_temperature',
                    'tait_gamma', 'tait_B', 'tait_rho0', 'tait_c0', 'tait_p_cav', 'tait_p0', 'tait_viscosity', 'tait_gruneisen', 'tait_variant', 'tait_variant_str',
                    'bulk_viscosity_b1', 'bulk_viscosity_b2'
                ]);
                if (visibleKeys.some(isErosionKey)) {
                    addGroup('mat_erosion', 'Constitutive Erosion & Node-Splitting', visibleKeys.filter(isErosionKey));
                }
                return groups;
            }

            const flawGroupKeys = ['enable_heterogeneity', 'weibull_modulus', 'weibull_scale', 'weibull_ref_volume', 'weibull_corr_length', 'weibull_seed'];

            if (matModel === 'Concrete Damage Plasticity (CDP)') {
                addGroup('mat_law', 'Constitutive Law & Presets', ['material_model', 'preset', 'transfer_scheme', 'mpm_formulation']);
                addGroup('mat_elasticity', 'Elasticity & Mass Density', ['density', 'youngs_modulus', 'poissons_ratio']);
                addGroup('mat_cdp', 'Concrete Damage Plasticity (CDP)', ['cdp_f_t0', 'cdp_f_c0', 'cdp_g_f', 'cdp_l_ch']);
                if (visibleKeys.some(isErosionKey)) {
                    addGroup('mat_erosion', 'Constitutive Erosion & Node-Splitting', visibleKeys.filter(isErosionKey));
                }
                if (visibleKeys.some(k => k === 'enable_heterogeneity' || k.startsWith('weibull_'))) {
                    addGroup('mat_flaws', 'Microstructural Flaws & Heterogeneity', flawGroupKeys);
                }
                return groups;
            }

            if (matModel === 'Hill48 Orthotropic') {
                addGroup('mat_law', 'Constitutive Law & Presets', ['material_model', 'preset', 'transfer_scheme', 'mpm_formulation']);
                addGroup('mat_elasticity', 'Elasticity & Mass Density', ['density', 'youngs_modulus', 'poissons_ratio']);
                addGroup('mat_hill48', 'Hill48 Anisotropic Yield Tensor', ['hill_F', 'hill_G', 'hill_H', 'hill_L', 'hill_M', 'hill_N', 'hill_sigma_y0']);
                addGroup('mat_failure', 'Constitutive Failure & Spall', ['failure_strain', 'tensile_failure_stress']);
                if (visibleKeys.some(isErosionKey)) {
                    addGroup('mat_erosion', 'Constitutive Erosion & Node-Splitting', visibleKeys.filter(isErosionKey));
                }
                if (visibleKeys.some(k => k === 'enable_heterogeneity' || k.startsWith('weibull_'))) {
                    addGroup('mat_flaws', 'Microstructural Flaws & Heterogeneity', flawGroupKeys);
                }
                return groups;
            }

            if (matModel === 'Yeoh Hyperelastic' || matModel === 'Mooney-Rivlin Hyperelastic') {
                addGroup('mat_law', 'Constitutive Law & Presets', ['material_model', 'preset', 'transfer_scheme', 'mpm_formulation']);
                if (matModel === 'Yeoh Hyperelastic') {
                    addGroup('mat_hyperelastic', 'Yeoh Hyperelastic Strain Energy', ['density', 'yeoh_c10', 'yeoh_c20', 'yeoh_c30', 'k_bulk']);
                } else {
                    addGroup('mat_hyperelastic', 'Mooney-Rivlin Strain Energy', ['density', 'mr_c10', 'mr_c01', 'k_bulk']);
                }
                addGroup('mat_failure', 'Constitutive Failure & Spall', ['failure_strain', 'tensile_failure_stress']);
                if (visibleKeys.some(isErosionKey)) {
                    addGroup('mat_erosion', 'Constitutive Erosion & Node-Splitting', visibleKeys.filter(isErosionKey));
                }
                if (visibleKeys.some(k => k === 'enable_heterogeneity' || k.startsWith('weibull_'))) {
                    addGroup('mat_flaws', 'Microstructural Flaws & Heterogeneity', flawGroupKeys);
                }
                if (visibleKeys.some(k => k === 'enable_anisotropy' || k.startsWith('anisotropy_'))) {
                    addGroup('mat_aniso', 'Directional Anisotropy & Orthotropy', ['enable_anisotropy', 'anisotropy_ratio', 'anisotropy_axis', 'anisotropy_dir_x', 'anisotropy_dir_y', 'anisotropy_dir_z']);
                }
                return groups;
            }

            if (matModel === 'Linear Elastic') {
                addGroup('mat_law', 'Constitutive Law & Presets', ['material_model', 'preset', 'transfer_scheme', 'mpm_formulation']);
                addGroup('mat_elasticity', 'Elasticity & Spall Failure', ['density', 'youngs_modulus', 'poissons_ratio', 'tensile_failure_stress']);
                if (visibleKeys.some(isErosionKey)) {
                    addGroup('mat_erosion', 'Constitutive Erosion & Node-Splitting', visibleKeys.filter(isErosionKey));
                }
                if (visibleKeys.some(k => k === 'enable_heterogeneity' || k.startsWith('weibull_'))) {
                    addGroup('mat_flaws', 'Microstructural Flaws & Heterogeneity', flawGroupKeys);
                }
                if (visibleKeys.some(k => k === 'enable_anisotropy' || k.startsWith('anisotropy_'))) {
                    addGroup('mat_aniso', 'Directional Anisotropy & Orthotropy', ['enable_anisotropy', 'anisotropy_ratio', 'anisotropy_axis', 'anisotropy_dir_x', 'anisotropy_dir_y', 'anisotropy_dir_z']);
                }
                return groups;
            }

            if (matModel === 'Johnson-Cook + Mie-Grüneisen' || matModel === 'Johnson-Cook') {
                addGroup('mat_law', 'Constitutive Law & Presets', ['material_model', 'preset', 'transfer_scheme', 'smooth_plastic_strain', 'nonlocal_radius', 'enable_crack_splitting', 'mpm_formulation']);
                addGroup('mat_elasticity', 'Elasticity & Mass Density', ['density', 'youngs_modulus', 'poissons_ratio']);
                addGroup('mat_jc_plasticity', 'Johnson-Cook Viscoplasticity', ['jc_A', 'jc_B', 'jc_n', 'jc_C', 'jc_m', 'T_melt', 'T_room', 'initial_temperature', 'Cp']);
                addGroup('mat_jc_damage', 'Failure & Spall Fracture', ['failure_strain', 'tensile_failure_stress', 'jc_d1', 'jc_d2', 'jc_d3', 'jc_d4', 'jc_d5', 'enable_failed_cohesion', 'failed_bulking_limit', 'cohesive_fracture_energy']);
                addGroup('mat_shock_eos', 'Mie-Grüneisen Shock EOS', ['mg_gamma0', 'mg_c0', 'mg_s']);
                if (visibleKeys.some(isErosionKey)) {
                    addGroup('mat_erosion', 'Constitutive Erosion & Node-Splitting', visibleKeys.filter(isErosionKey));
                }
                if (visibleKeys.some(k => k === 'enable_heterogeneity' || k.startsWith('weibull_'))) {
                    addGroup('mat_flaws', 'Microstructural Flaws & Heterogeneity', flawGroupKeys);
                }
                if (visibleKeys.some(k => k === 'enable_anisotropy' || k.startsWith('anisotropy_'))) {
                    addGroup('mat_aniso', 'Directional Anisotropy & Orthotropy', ['enable_anisotropy', 'anisotropy_ratio', 'anisotropy_axis', 'anisotropy_dir_x', 'anisotropy_dir_y', 'anisotropy_dir_z']);
                }
                return groups;
            }

            if (matModel === 'Steinberg-Guinan') {
                addGroup('mat_law', 'Constitutive Law & Presets', ['material_model', 'preset', 'transfer_scheme', 'smooth_plastic_strain', 'nonlocal_radius', 'enable_crack_splitting', 'mpm_formulation']);
                addGroup('mat_elasticity', 'Elasticity & Mass Density', ['density', 'youngs_modulus', 'poissons_ratio']);
                addGroup('mat_sg_plasticity', 'Steinberg-Guinan High-Rate Plasticity', ['sg_Y0', 'sg_Ymax', 'sg_beta', 'sg_n', 'sg_bp', 'sg_bT', 'T_melt', 'T_room', 'initial_temperature', 'Cp']);
                addGroup('mat_shock_eos', 'Mie-Grüneisen Shock EOS', ['mg_gamma0', 'mg_c0', 'mg_s']);
                addGroup('mat_failure', 'Constitutive Failure & Spall', ['failure_strain', 'tensile_failure_stress']);
                if (visibleKeys.some(isErosionKey)) {
                    addGroup('mat_erosion', 'Constitutive Erosion & Node-Splitting', visibleKeys.filter(isErosionKey));
                }
                if (visibleKeys.some(k => k === 'enable_heterogeneity' || k.startsWith('weibull_'))) {
                    addGroup('mat_flaws', 'Microstructural Flaws & Heterogeneity', flawGroupKeys);
                }
                if (visibleKeys.some(k => k === 'enable_anisotropy' || k.startsWith('anisotropy_'))) {
                    addGroup('mat_aniso', 'Directional Anisotropy & Orthotropy', ['enable_anisotropy', 'anisotropy_ratio', 'anisotropy_axis', 'anisotropy_dir_x', 'anisotropy_dir_y', 'anisotropy_dir_z']);
                }
                return groups;
            }

            if (['RHT Concrete', 'Karagozian & Case (K&C)', 'K&C Concrete', 'CSCM Concrete'].includes(matModel)) {
                addGroup('mat_law', 'Constitutive Law & Presets', ['material_model', 'preset', 'transfer_scheme', 'smooth_plastic_strain', 'enable_crack_splitting', 'mpm_formulation']);
                addGroup('mat_elasticity', 'Elasticity & Mass Density', ['density', 'youngs_modulus', 'poissons_ratio']);
                addGroup('mat_strength', 'Concrete Core Strength & Fracture', ['fc', 'ft', 'G_f', 'moisture_content', 'dif_cap_compression', 'dif_cap_tension']);
                const concreteKeys = visibleKeys.filter(k => k.startsWith('rht_') || k.startsWith('kc_') || k.startsWith('cscm_'));
                if (concreteKeys.length > 0) {
                    addGroup('mat_concrete_adv', 'Advanced Concrete Damage Parameters', concreteKeys);
                }
                addGroup('mat_failure', 'Constitutive Failure & Spall', ['failure_strain', 'tensile_failure_stress', 'directional_crack_band', 'nonlocal_radius']);
                if (visibleKeys.some(isErosionKey)) {
                    addGroup('mat_erosion', 'Constitutive Erosion & Node-Splitting', visibleKeys.filter(isErosionKey));
                }
                if (visibleKeys.some(k => k === 'enable_heterogeneity' || k.startsWith('weibull_'))) {
                    addGroup('mat_flaws', 'Microstructural Flaws & Heterogeneity', flawGroupKeys);
                }
                if (visibleKeys.some(k => k === 'enable_anisotropy' || k.startsWith('anisotropy_'))) {
                    addGroup('mat_aniso', 'Directional Anisotropy & Orthotropy', ['enable_anisotropy', 'anisotropy_ratio', 'anisotropy_axis', 'anisotropy_dir_x', 'anisotropy_dir_y', 'anisotropy_dir_z']);
                }
                return groups;
            }

            if (matModel === 'Crushable Foam' || matModel === 'Deshpande-Fleck Foam') {
                addGroup('mat_law', 'Constitutive Law & Presets', ['material_model', 'preset', 'transfer_scheme', 'smooth_plastic_strain', 'enable_crack_splitting', 'mpm_formulation']);
                addGroup('mat_elasticity', 'Elasticity & Mass Density', ['density', 'youngs_modulus', 'poissons_ratio']);
                addGroup('mat_foam', 'Crushable Foam Compaction (*MAT_063)', ['foam_plateau_stress', 'foam_densification_strain', 'foam_alpha', 'foam_hardening', 'yield_stress', 'hardening_modulus']);
                addGroup('mat_failure', 'Constitutive Failure & Spall', ['failure_strain', 'tensile_failure_stress']);
                if (visibleKeys.some(isErosionKey)) {
                    addGroup('mat_erosion', 'Constitutive Erosion & Node-Splitting', visibleKeys.filter(isErosionKey));
                }
                if (visibleKeys.some(k => k === 'enable_heterogeneity' || k.startsWith('weibull_'))) {
                    addGroup('mat_flaws', 'Microstructural Flaws & Heterogeneity', flawGroupKeys);
                }
                return groups;
            }

            if (matModel === 'Johnson-Holmquist JH-2') {
                addGroup('mat_law', 'Constitutive Law & Presets', ['material_model', 'preset', 'transfer_scheme', 'smooth_plastic_strain', 'enable_crack_splitting', 'mpm_formulation']);
                addGroup('mat_elasticity', 'Elasticity & Mass Density', ['density', 'youngs_modulus', 'poissons_ratio']);
                addGroup('mat_jh2_strength', 'JH-2 Strength & HEL Envelope (*MAT_110)', ['jh2_sigma_hel', 'jh2_p_hel', 'jh2_t_max', 'jh2_A', 'jh2_N', 'jh2_B', 'jh2_M', 'jh2_C']);
                addGroup('mat_jh2_eos', 'JH-2 Polynomial EOS & Damage', ['jh2_D1', 'jh2_D2', 'jh2_K1', 'jh2_K2', 'jh2_K3', 'jh2_beta']);
                addGroup('mat_failure', 'Constitutive Failure & Spall', ['failure_strain', 'tensile_failure_stress']);
                if (visibleKeys.some(isErosionKey)) {
                    addGroup('mat_erosion', 'Constitutive Erosion & Node-Splitting', visibleKeys.filter(isErosionKey));
                }
                if (visibleKeys.some(k => k === 'enable_heterogeneity' || k.startsWith('weibull_'))) {
                    addGroup('mat_flaws', 'Microstructural Flaws & Heterogeneity', flawGroupKeys);
                }
                if (visibleKeys.some(k => k === 'enable_anisotropy' || k.startsWith('anisotropy_'))) {
                    addGroup('mat_aniso', 'Directional Anisotropy & Orthotropy', ['enable_anisotropy', 'anisotropy_ratio', 'anisotropy_axis', 'anisotropy_dir_x', 'anisotropy_dir_y', 'anisotropy_dir_z']);
                }
                return groups;
            }

            if (['Drucker-Prager', 'DruckerPrager', 'Mohr-Coulomb', 'MohrCoulomb', 'Mohr-Coulomb Geotech'].includes(matModel)) {
                addGroup('mat_law', 'Constitutive Law & Presets', ['material_model', 'preset', 'transfer_scheme', 'smooth_plastic_strain', 'enable_crack_splitting', 'mpm_formulation']);
                addGroup('mat_elasticity', 'Elasticity & Mass Density', ['density', 'youngs_modulus', 'poissons_ratio']);
                addGroup('mat_geotech', 'Geotechnical Friction & Cohesion (*MAT_173)', ['dp_cohesion', 'dp_friction_angle', 'dp_dilatancy_angle', 'dp_tensile_cutoff', 'dp_hardening_modulus']);
                addGroup('mat_failure', 'Constitutive Failure & Spall', ['failure_strain', 'tensile_failure_stress']);
                if (visibleKeys.some(isErosionKey)) {
                    addGroup('mat_erosion', 'Constitutive Erosion & Node-Splitting', visibleKeys.filter(isErosionKey));
                }
                if (visibleKeys.some(k => k === 'enable_heterogeneity' || k.startsWith('weibull_'))) {
                    addGroup('mat_flaws', 'Microstructural Flaws & Heterogeneity', flawGroupKeys);
                }
                if (visibleKeys.some(k => k === 'enable_anisotropy' || k.startsWith('anisotropy_'))) {
                    addGroup('mat_aniso', 'Directional Anisotropy & Orthotropy', ['enable_anisotropy', 'anisotropy_ratio', 'anisotropy_axis', 'anisotropy_dir_x', 'anisotropy_dir_y', 'anisotropy_dir_z']);
                }
                return groups;
            }

            if (matModel === 'Geological Cap (MAT_025)' || matModel === 'Geological Cap') {
                addGroup('mat_law', 'Constitutive Law & Presets', ['material_model', 'preset', 'transfer_scheme', 'smooth_plastic_strain', 'enable_crack_splitting', 'mpm_formulation']);
                addGroup('mat_elasticity', 'Elasticity & Mass Density', ['density', 'youngs_modulus', 'poissons_ratio']);
                addGroup('mat_geotech', 'Shear Failure Envelope', ['dp_cohesion', 'dp_friction_angle', 'dp_dilatancy_angle', 'dp_tensile_cutoff']);
                addGroup('mat_cap', 'Elliptic Volumetric Hardening Cap (*MAT_025)', ['cap_X0', 'cap_W', 'cap_D1', 'cap_D2', 'cap_R']);
                addGroup('mat_failure', 'Constitutive Failure & Spall', ['failure_strain', 'tensile_failure_stress']);
                if (visibleKeys.some(isErosionKey)) {
                    addGroup('mat_erosion', 'Constitutive Erosion & Node-Splitting', visibleKeys.filter(isErosionKey));
                }
                if (visibleKeys.some(k => k === 'enable_heterogeneity' || k.startsWith('weibull_'))) {
                    addGroup('mat_flaws', 'Microstructural Flaws & Heterogeneity', flawGroupKeys);
                }
                if (visibleKeys.some(k => k === 'enable_anisotropy' || k.startsWith('anisotropy_'))) {
                    addGroup('mat_aniso', 'Directional Anisotropy & Orthotropy', ['enable_anisotropy', 'anisotropy_ratio', 'anisotropy_axis', 'anisotropy_dir_x', 'anisotropy_dir_y', 'anisotropy_dir_z']);
                }
                return groups;
            }

            if (matModel === 'Hoek-Brown Rock') {
                addGroup('mat_law', 'Constitutive Law & Presets', ['material_model', 'preset', 'transfer_scheme', 'smooth_plastic_strain', 'enable_crack_splitting', 'mpm_formulation']);
                addGroup('mat_elasticity', 'Elasticity & Mass Density', ['density', 'youngs_modulus', 'poissons_ratio']);
                addGroup('mat_hoekbrown', 'Hoek-Brown Generalized Rock Mass', ['hb_sigma_ci', 'hb_mi', 'hb_gsi', 'hb_D', 'dp_dilatancy_angle']);
                addGroup('mat_failure', 'Constitutive Failure & Spall', ['failure_strain', 'tensile_failure_stress']);
                if (visibleKeys.some(isErosionKey)) {
                    addGroup('mat_erosion', 'Constitutive Erosion & Node-Splitting', visibleKeys.filter(isErosionKey));
                }
                if (visibleKeys.some(k => k === 'enable_heterogeneity' || k.startsWith('weibull_'))) {
                    addGroup('mat_flaws', 'Microstructural Flaws & Heterogeneity', flawGroupKeys);
                }
                if (visibleKeys.some(k => k === 'enable_anisotropy' || k.startsWith('anisotropy_'))) {
                    addGroup('mat_aniso', 'Directional Anisotropy & Orthotropy', ['enable_anisotropy', 'anisotropy_ratio', 'anisotropy_axis', 'anisotropy_dir_x', 'anisotropy_dir_y', 'anisotropy_dir_z']);
                }
                return groups;
            }

            // Default Hypoelastic / General Solid
            addGroup('mat_law', 'Constitutive Law & Presets', ['material_model', 'preset', 'transfer_scheme', 'smooth_plastic_strain', 'enable_crack_splitting', 'mpm_formulation']);
            addGroup('mat_elasticity', 'Elasticity & Mass Density', ['density', 'youngs_modulus', 'poissons_ratio']);
            addGroup('mat_strength', 'Plastic Yield, Hardening & Cowper-Symonds Rate (*MAT_024)', ['yield_stress', 'hardening_modulus', 'cs_C', 'cs_P']);
            addGroup('mat_failure', 'Constitutive Failure & Spall', ['failure_strain', 'tensile_failure_stress', 'directional_crack_band', 'nonlocal_radius']);
            if (visibleKeys.some(isErosionKey)) {
                addGroup('mat_erosion', 'Constitutive Erosion & Node-Splitting', visibleKeys.filter(isErosionKey));
            }
            if (visibleKeys.some(k => k === 'enable_heterogeneity' || k.startsWith('weibull_'))) {
                addGroup('mat_flaws', 'Microstructural Flaws & Heterogeneity', flawGroupKeys);
            }
            if (visibleKeys.some(k => k === 'enable_anisotropy' || k.startsWith('anisotropy_'))) {
                addGroup('mat_aniso', 'Directional Anisotropy & Orthotropy', ['enable_anisotropy', 'anisotropy_ratio', 'anisotropy_axis', 'anisotropy_dir_x', 'anisotropy_dir_y', 'anisotropy_dir_z']);
            }
            return groups;
        }

        if (node.type === 'MPMDomain2D' || node.type === 'MPMDomain3D') {
            addGroup('mpm_numerics', 'Discretization & Particle Formulation', ['transfer_scheme', 'particle_distribution', 'boundary_filling', 'ppc', 'smooth_plastic_strain', 'nonlocal_radius', 'enable_crack_splitting', 'mpm_formulation']);
            addGroup('mpm_time', 'Velocity Scheme & Time Stepping', ['velocity_scheme', 'flip_blend', 'space_time_scheme', 'cfl', 'endtime']);
            if (node.type === 'MPMDomain3D') {
                addGroup('mpm_dem_contact', 'Multi-Body Contact, Impact Welding & Thermal Mechanics', ['contact_method', 'bardenhagen_grouping_policy', 'bardenhagen_initial_tie', 'enable_impact_welding', 'enable_frictional_heating', 'enable_thermal_conduction', 'enable_dem_contact', 'dem_contact_mode', 'dem_velocity_threshold', 'dem_friction', 'dem_restitution', 'dem_contact_scale']);
            }
            addGroup('mpm_hardware', 'Hardware & Precision', ['device', 'precision']);
            const remaining = visibleKeys.filter(k => !assignedKeys.has(k));
            addGroup('general', 'General & Custom Parameters', remaining);
            return groups;
        }

        if (node.type === 'SPHDomain3D') {
            addGroup('sph_hardware', 'Hardware, Precision & Triggers', ['device', 'precision', 'connected_detonators', 'morton_sort_interval', 'cfl', 'endtime']);
            addGroup('sph_ale_riemann', 'γ-SPH ALE & Riemann Formulation', ['ale_mode', 'kernel_type', 'flux_scheme', 'gradient_correction', 'time_integrator', 'ale_shift_coeff', 'gamma_stab', 'av_alpha', 'av_beta']);
            addGroup('sph_seeding', 'Particle Seeding & Adaptive Kernel Length (h)', ['ppc', 'particle_spacing', 'particle_distribution', 'boundary_filling', 'h_factor', 'h_min_ratio', 'h_max_ratio', 'enable_gas_splitting', 'split_ratio', 'split_capacity_factor', 'max_split_level']);
            addGroup('sph_contact_therm', 'Multi-Body Contact, Fracture & Thermomechanics', ['contact_friction', 'contact_stiffness', 'enable_frictional_heating', 'enable_thermal_conduction', 'thermal_diffusivity', 'enable_timestep_erosion', 'timestep_erosion_factor']);
            addGroup('sph_bc_body', 'Boundary Conditions, Hydrostatics & Gravity', ['enable_hydrostatic_init', 'ambient_pressure', 'hydrostatic_surface_z', 'gravity_x', 'gravity_y', 'gravity_z', 'bc_x_min', 'bc_x_max', 'bc_y_min', 'bc_y_max', 'bc_z_min', 'bc_z_max']);
            const remaining = visibleKeys.filter(k => !assignedKeys.has(k));
            addGroup('general', 'General & Custom Parameters', remaining);
            return groups;
        }

        if (node.type === 'Obstacle') {
            addGroup('obs_geom', '2D Axisymmetric / Planar Box Bounds', ['r1', 'r2', 'z1', 'z2']);
            addGroup('obs_mech', 'Structural Yield & Destructibility', ['is_destructible', 'yield_stress', 'rho']);
            const remaining = visibleKeys.filter(k => !assignedKeys.has(k));
            addGroup('general', 'General & Custom Parameters', remaining);
            return groups;
        }

        if (node.type === 'MPMObject2D' || node.type === 'MPMObject3D' || node.type === 'SPHObject3D') {
            if (node.type === 'MPMObject3D' && ctx.hasSPH) {
                if (node.parameters['ale_mode_override'] === undefined) node.parameters['ale_mode_override'] = 'Inherit';
                if (node.parameters['is_rigid'] === undefined) node.parameters['is_rigid'] = false;
                if (node.parameters['is_fixed'] === undefined) node.parameters['is_fixed'] = false;
                if (!visibleKeys.includes('ale_mode_override')) visibleKeys.push('ale_mode_override');
                if (!visibleKeys.includes('is_rigid')) visibleKeys.push('is_rigid');
                if (!visibleKeys.includes('is_fixed')) visibleKeys.push('is_fixed');
            }
            addGroup('obj_mat', 'Constitutive Material & Velocity Group', ['target_domain', 'material', 'velocity_group', 'ale_mode_override']);
            addGroup('mpm_seeding', 'Particle Seeding & Discretization', ['particle_distribution', 'boundary_filling', 'ppc']);
            addGroup('mpm_geom', 'Geometry, Mesh & Domain Bounds', ['shape_type', 'origin_mode', 'stl_file', 'voxelization_method', 'scale_x', 'scale_y', 'scale_z', 'pos_x', 'pos_y', 'pos_z', 'rot_x', 'rot_y', 'rot_z', 'size_x', 'size_y', 'size_z', 'radius', 'inner_radius', 'height', 'clip_z_min', 'clip_z_max']);
            addGroup('mpm_kinematics', 'Boundary Conditions & Kinematics', ['is_rigid', 'is_fixed', 'vel_x', 'vel_y', 'vel_z', 'angular_vel', 'angular_vel_x', 'angular_vel_y', 'angular_vel_z']);
            const remaining = visibleKeys.filter(k => !assignedKeys.has(k));
            addGroup('general', 'General & Custom Parameters', remaining);
            return groups;
        }

        if (node.type === 'MPMContactCoupler3D') {
            addGroup('mpm_coupler_group', 'Bardenhagen Velocity Field Coupling', ['target_domain', 'coupler_mode', 'coupler_group_tag']);
            return groups;
        }

        if (node.type === 'FEMDomain3D') {
            const cStr = String(node.parameters?.contact_search_method || 'Hierarchical Octave Hash Grid');
            const cBadge = cStr.includes('Pinball') ? '● Element Pinball' : (cStr.includes('BVH') ? 'Linear BVH' : 'Octave Grid');
            addGroup('fem_contact', `Contact Solver · ${cBadge}`, ['contact_search_method', 'pinball_radius_scale', 'erode_to_pinballs', 'crack_open_erosion_ratio', 'contact_penalty_scale', 'contact_damping', 'friction_static', 'friction_kinetic']);
            addGroup('fem_global_disc', 'Global Voxel Size & Element Type', ['voxel_size', 'element_topology', 'merge_coincident_nodes', 'node_merge_tolerance', 'rebar_formulation']);
            addGroup('fem_numerics', 'Hardware & Time Integration', ['device', 'precision', 'connected_detonators', 'cfl', 'endtime', 'enable_timestep_erosion', 'timestep_erosion_factor', 'min_volume_ratio', 'hourglass_model', 'hourglass_coeff', 'bulk_viscosity_b1', 'bulk_viscosity_b2']);
            addGroup('fem_domain_bc', 'Domain Boundary Conditions (6-Face)', ['bc_x_min', 'bc_x_max', 'bc_y_min', 'bc_y_max', 'bc_z_min', 'bc_z_max']);
            addGroup('fem_damage', 'Damage Regularization & MPM Debris Conversion', [
                'enable_directional_crack_band', 'enable_nonlocal_damage',
                'debris_velocity_smoothing', 'debris_clumping', 'debris_max_clump_size', 'random_seed',
                'convert_failed_elements_to_mpm', 'mpm_particles_per_failed_element'
            ]);
            const remaining = visibleKeys.filter(k => !assignedKeys.has(k));
            addGroup('general', 'General & Custom Parameters', remaining);
            return groups;
        }

        if (node.type === 'FEMObject3D') {
            addGroup('fem_geom', 'Geometry & Mesh Discretization', ['shape_type', 'element_topology', 'origin_mode', 'stl_file', 'scale_x', 'scale_y', 'scale_z', 'pos_x', 'pos_y', 'pos_z', 'rot_x', 'rot_y', 'rot_z', 'size_x', 'size_y', 'size_z', 'radius', 'inner_radius', 'height', 'nx', 'ny', 'nz', 'voxel_size', 'k_file', 'scale_factor']);
            addGroup('fem_bc', 'Boundary Conditions & Kinematics', ['boundary_condition', 'vel_x', 'vel_y', 'vel_z', 'angular_vel_x', 'angular_vel_y', 'angular_vel_z']);
            addGroup('fem_obj_erosion', 'Object Erosion & Cohesive Override', ['erosion_source', 'enable_strain_erosion', 'erosion_strain', 'enable_stress_erosion', 'erosion_stress', 'enable_damage_erosion', 'max_damage', 'enable_timestep_erosion', 'timestep_erosion_factor', 'min_volume_ratio', 'max_volume_ratio', 'enable_cohesive_splitting', 'cohesive_fracture_energy']);
            const remaining = visibleKeys.filter(k => !assignedKeys.has(k));
            addGroup('general', 'General & Custom Parameters', remaining);
            return groups;
        }

        if (node.type === 'FEMBeam3D' || node.type === 'FEMRebar3D') {
            addGroup('fem_beam_assign', 'Domain & Material Assignment', ['target_domain', 'material']);
            addGroup('fem_beam_geom', '3D Endpoints, Cross-Section & Failure', ['node1_x', 'node1_y', 'node1_z', 'node2_x', 'node2_y', 'node2_z', 'radius', 'diameter', 'cross_section_area', 'failure_strain']);
            const remaining = visibleKeys.filter(k => !assignedKeys.has(k));
            addGroup('general', 'General & Custom Parameters', remaining);
            return groups;
        }

        if (node.type === 'FEMFSICoupler3D') {
            addGroup('fsi_numerics', 'FSI Coupling & Time Stepping', ['cfl', 'endtime', 'coupling_scheme', 'pressure_integration']);
            addGroup('fsi_interface', 'Fluid Interface & Cavitation', ['uncovering_method', 'erosion_venting', 'vacuum_density', 'vacuum_pressure']);
            const remaining = visibleKeys.filter(k => !assignedKeys.has(k));
            addGroup('general', 'General & Custom Parameters', remaining);
            return groups;
        }

        if (node.type === 'FSICoupler2D' || node.type === 'FSICoupler3D') {
            addGroup('fsi_numerics', 'FSI Coupling & Numerics', ['cfl', 'endtime', 'coupling_interval', 'coupling_scheme', 'interpolation_scheme', 'fsi_substeps']);
            addGroup('fsi_structure', 'Structural Dynamics & Properties', ['structure_motion_type', 'structure_mass', 'structure_stiffness', 'structure_damping', 'structure_init_pos', 'structure_init_vel']);
            const remaining = visibleKeys.filter(k => !assignedKeys.has(k));
            addGroup('general', 'General & Custom Parameters', remaining);
            return groups;
        }

        if (node.type === 'DomainMesh' || isDomainMesh2DNode(node.type) || isDomainMesh3DNode(node.type)) {
            addGroup('mesh_geom', 'Domain Resolution & Grid Geometry', [
                'dimension', 'coordinate_system', 'domain_radius',
                'xmin', 'xmax', 'ymin', 'ymax', 'zmin', 'zmax',
                'x_min', 'x_max', 'y_min', 'y_max', 'z_min', 'z_max',
                'min_r', 'max_r', 'min_z', 'max_z',
                'cell_size', 'nx', 'ny', 'nz'
            ]);
            addGroup('mesh_bc', 'Boundary Conditions', [
                'left_bc', 'right_bc',
                'bc_x_min', 'bc_x_max', 'bc_y_min', 'bc_y_max',
                'bc_r_min', 'bc_r_max',
                'bc_z_min', 'bc_z_max',
                'x_min_bc', 'x_max_bc', 'y_min_bc', 'y_max_bc', 'z_min_bc', 'z_max_bc'
            ]);
            const remaining = visibleKeys.filter(k => !assignedKeys.has(k));
            addGroup('general', 'General & Custom Parameters', remaining);
            return groups;
        }

        if (node.type === 'CFDSolver' || node.type === 'CFDSolver2D' || node.type === 'CFDSolver3D') {
            addGroup('cfd_pipeline', 'Pipeline Connections & Ambient Air', ['domain_mesh', 'ambient_air_material', 'explosive_charge']);
            addGroup('cfd_numerics', 'Numerics, Flux & Time Stepping', ['cfl', 'endtime', 'space_time_scheme', 'flux_scheme', 'slope_limiter', 'time_scheme']);
            if (node.type === 'CFDSolver2D') {
                addGroup('cfd_amr', '2D Adaptive Mesh Refinement (AMR)', ['mesh_type', 'amr_max_levels', 'amr_tile_size', 'amr_threshold', 'amr_coarsen_ratio']);
            }
            addGroup('cfd_hardware', 'Hardware & Execution Mode', ['device', 'precision', 'init_mode', 'telemetry_mode', 'telemetry_interval_ms', 'enable_gauges', 'enable_vtk']);
            const remaining = visibleKeys.filter(k => !assignedKeys.has(k));
            addGroup('general', 'General & Custom Parameters', remaining);
            return groups;
        }

        if (node.type === 'MarineHarbourDomain') {
            addGroup('harbour_pipeline', 'UNDEX Pipeline Connections & Topology', ['seawater_material', 'seabed_foundation', 'ambient_air_material', 'explosive_charge', 'connected_detonators']);
            addGroup('harbour_arch', 'UNDEX Multi-Physics Coupling Architecture', ['undex_coupling_method', 'water_discretization_mode', 'seabed_mesh_type']);
            addGroup('harbour_strat', 'Water Column & Stratification', ['water_surface_z', 'seabed_surface_z', 'gravity_z', 'k0_earth_pressure']);
            addGroup('harbour_sleeve', 'Near-Field Eulerian/MPM Sleeve', ['nearfield_sleeve_radius', 'nearfield_ppc', 'vertical_sleeve_breach', 'weber_breakup_threshold']);
            addGroup('harbour_seabed', 'Geotechnical Seabed & Crater', ['crater_bed_width', 'crater_bed_depth']);
            addGroup('harbour_numerics', 'Numerics, Hardware & Stepping', ['cfl', 'endtime', 'flux_scheme', 'spatial_order', 'temporal_order', 'space_time_scheme', 'device', 'precision', 'init_mode']);
            const remaining = visibleKeys.filter(k => !assignedKeys.has(k));
            addGroup('general', 'General & Custom Parameters', remaining);
            return groups;
        }

        if (node.type === 'Charge1D' || node.type === 'Charge2D' || node.type === 'Charge3D') {
            addGroup('charge_pipeline', 'Pipeline Connections & Target Domain', ['target_domain', 'material']);
            addGroup('charge_mat', 'Explosive Material & EOS', ['material']);
            addGroup('charge_mass_shape', 'Explosive Mass & Charge Shape', ['charge_mass', 'charge_shape']);
            if (node.type === 'Charge3D') {
                addGroup('charge_discretization', 'Phase Tracking & Particle Discretization', ['ppc']);
            }
            addGroup('charge_geom', 'Spatial Placement & Dimensions', ['charge_x', 'charge_y', 'charge_z', 'charge_r', 'charge_radius', 'charge_height', 'charge_aspect_ratio', 'charge_lx', 'charge_ly', 'charge_lz', 'charge_rot_x', 'charge_rot_y', 'charge_rot_z']);
            addGroup('charge_display', 'Display Properties', ['charge_opacity']);
            const remaining = visibleKeys.filter(k => !assignedKeys.has(k));
            addGroup('general', 'General & Custom Parameters', remaining);
            return groups;
        }

        if (['MPMObject2D', 'MPMObject3D', 'SPHObject3D', 'FEMObject3D'].includes(node.type as string)) {
            addGroup('obj_mat', 'Constitutive Material & EOS', ['material']);
            addGroup('obj_geom', 'Geometry & Placement', ['shape_type', 'boundary_condition', 'pos_x', 'pos_y', 'pos_z', 'size_x', 'size_y', 'size_z', 'radius', 'inner_radius', 'height', 'nx', 'ny', 'nz', 'scale_x', 'scale_y', 'scale_z', 'stl_file', 'k_file']);
            addGroup('obj_kinematics', 'Initial Kinematics & Velocity', ['vel_x', 'vel_y', 'vel_z', 'angular_vel', 'angular_vel_x', 'angular_vel_y', 'angular_vel_z']);
            addGroup('obj_sampling', 'Particle Distribution & Boundary', ['particle_distribution', 'boundary_filling', 'voxelization_method']);
            const remaining = visibleKeys.filter(k => !assignedKeys.has(k));
            addGroup('general', 'General & Custom Parameters', remaining);
            return groups;
        }

        if (node.type === 'DetonatorLocation' || node.type === 'DetonatorLocation3D' || node.type === 'TriggerLocation' || node.type === 'TriggerLocation3D') {
            const is3D = node.type === 'DetonatorLocation3D' || node.type === 'TriggerLocation3D';
            const geomKeys = is3D 
                ? ['detonator_x', 'detonator_y', 'detonator_z', 'detonator_radius']
                : ['detonator_r', 'detonator_z', 'detonator_radius'];
            addGroup('det_geom', 'Detonator Geometry & Position', geomKeys);
            addGroup('det_timing', 'Initiation Timing', ['time_delay', 'detonator_time']);
            addGroup('det_kinematics', 'Kinematics & Tracking', ['track_mpm_velocity']);
            const remaining = visibleKeys.filter(k => !assignedKeys.has(k));
            addGroup('general', 'General & Custom Parameters', remaining);
            return groups;
        }

        if (node.type === 'RemapNode' || node.type === 'Remap1DTo2DNode' || node.type === 'Remap1DTo3DNode' || node.type === 'Remap2DTo3DNode' || node.type === 'Remap3DTo3DNode') {
            addGroup('remap_pipeline', 'Pipeline Source & Target Coupling', ['source_model_id', 'target_solver']);
            addGroup('remap_geom', 'Spatial Burst Origin & Remap Cutoff', ['explosive_x', 'explosive_y', 'explosive_z', 'explosive_r', 'remap_radius']);
            const remaining = visibleKeys.filter(k => !assignedKeys.has(k));
            addGroup('general', 'General & Custom Parameters', remaining);
            return groups;
        }

        if (node.type === 'VTKOutput') {
            addGroup('vtk_format', 'Output Triggers & Formats', ['trigger_type', 'step_interval', 'time_interval', 'vtk_format', 'compression_level', 'float_precision', 'mpm_topology', 'custom_filename', 'vtk_dir', 'export_pvd']);
            addGroup('vtk_domains', 'Physics Domains & Strides', ['export_cfd_2d', 'export_slices', 'export_volumes', 'export_obstacles', 'export_stl_faces', 'stl_outside_domain', 'tessellate_stl_faces', 'tessellation_max_edge', 'export_fem', 'export_mpm', 'export_mpm_density_grid', 'volume_stride', 'slice_stride', 'roi_enabled', 'roi_xmin', 'roi_xmax', 'roi_ymin', 'roi_ymax', 'roi_zmin', 'roi_zmax', 'downsample_stride', 'fields']);
            addGroup('vtk_cfd_qty', 'CFD Eulerian Fluid Fields', ['qty_pressure', 'qty_density', 'qty_velocity', 'qty_energy', 'qty_reacted', 'qty_unreacted', 'qty_air', 'qty_overpressure', 'qty_impulse', 'qty_temperature', 'qty_afterburn_rate', 'qty_fuel_density']);
            addGroup('vtk_fem_qty', 'Solid FEM Structural Fields', ['qty_fem_stress', 'qty_fem_strain', 'qty_fem_pressure', 'qty_fem_temp', 'qty_fem_damage', 'qty_fem_vel', 'qty_fem_disp']);
            addGroup('vtk_mpm_qty', ctx.hasSPH ? 'γ-SPH Particle Fields' : 'Solid MPM Particle Fields', ['qty_mpm_stress', 'qty_mpm_strain', 'qty_mpm_damage', 'qty_mpm_pressure', 'qty_mpm_material_id', 'qty_mpm_object_id', 'qty_mpm_particle_density', 'qty_mpm_failed', 'qty_mpm_melted', 'qty_mpm_jacobian', 'qty_mpm_temp', 'qty_mpm_vel']);
            const remaining = visibleKeys.filter(k => !assignedKeys.has(k));
            addGroup('general', 'General & Custom Parameters', remaining);
            return groups;
        }

        if (node.type === 'VirtualGauges') {
            addGroup('gauges_format', 'Formats & Exporters', ['export_ascii', 'export_binary', 'export_hdf5']);
            addGroup('gauges_config', 'File & Sampling Config', ['source_mode', 'external_file_path', 'external_file_format', 'sampling_stride_steps', 'ascii_delimiter', 'ascii_precision', 'custom_filename', 'output_dir', 'include_header']);
            addGroup('gauges_quantities', 'Gauged Physical Fields', ['qty_pressure', 'qty_density', 'qty_velocity', 'qty_energy', 'qty_reacted', 'qty_unreacted', 'qty_air', 'qty_overpressure', 'qty_impulse', 'qty_temperature', 'qty_afterburn_rate', 'qty_fuel_density']);
            const remaining = visibleKeys.filter(k => !assignedKeys.has(k));
            addGroup('general', 'General & Custom Parameters', remaining);
            return groups;
        }

        if (node.type === 'TelemetryGraph' || node.type === 'TelemetryContour') {
            addGroup('telemetry_sampling', 'Sampling & Channel Settings', ['telemetry_channel', 'x_axis_mode', 'plot_stride', 'downsample_stride', 'refresh_rate']);
            addGroup('telemetry_display', 'Display & Color Mapping', ['colormap', 'min_y', 'max_y', 'show_grid', 'auto_scale', 'log_scale', 'interpolate']);
            const remaining = visibleKeys.filter(k => !assignedKeys.has(k));
            addGroup('general', 'General & Custom Parameters', remaining);
            return groups;
        }

        if (node.type === 'LSDynaImporter3D') {
            addGroup('dyna_import', 'LS-DYNA Input & Transform', ['k_file', 'scale_factor', 'pos_x', 'pos_y', 'pos_z', 'rot_x', 'rot_y', 'rot_z']);
            const remaining = visibleKeys.filter(k => !assignedKeys.has(k));
            addGroup('general', 'General & Custom Parameters', remaining);
            return groups;
        }

        if (node.type === 'STLGeometry') {
            addGroup('stl_import', 'CAD Geometry & Voxelization', ['stl_file', 'geometry_hash', 'voxelization_method', 'origin_mode']);
            addGroup('stl_transform', 'Scale, Position & Rotation', ['scale_x', 'scale_y', 'scale_z', 'pos_x', 'pos_y', 'pos_z', 'rot_x', 'rot_y', 'rot_z']);
            const remaining = visibleKeys.filter(k => !assignedKeys.has(k));
            addGroup('general', 'General & Custom Parameters', remaining);
            return groups;
        }

        if (node.type === 'PrimitiveGeometry3D') {
            addGroup('primitive_geom', 'Geometric Primitives & Voxelization', ['primitives', 'voxelization_method']);
            const remaining = visibleKeys.filter(k => !assignedKeys.has(k));
            addGroup('general', 'General & Custom Parameters', remaining);
            return groups;
        }

        // Generic fallback for any other custom node
        const numericsKeys = visibleKeys.filter(k => !assignedKeys.has(k) && (k.includes('cfl') || k.includes('order') || k.includes('flux') || k.includes('scheme') || k.includes('limiter') || k.includes('device') || k.includes('precision') || k.includes('threads') || k.includes('distribution') || k.includes('filling') || k.includes('blend') || k.includes('ppc') || k.includes('integration') || k.includes('hourglass') || k.includes('steps') || k.includes('uncovering')));
        addGroup('numerics', 'Numerics, Hardware & Time Stepping', numericsKeys);

        const meshKeys = visibleKeys.filter(k => !assignedKeys.has(k) && (k.includes('dim') || k.includes('cell') || k.includes('domain') || k.startsWith('n') || k.includes('radius') || k.includes('length') || k.includes('width') || k.includes('height') || k.includes('pos_') || k.includes('size_') || k.includes('stl_') || k.includes('k_file') || k.includes('scale_')));
        addGroup('mesh', 'Geometry, Mesh & Domain Bounds', meshKeys);

        const bcKeys = visibleKeys.filter(k => !assignedKeys.has(k) && (k.includes('_bc') || k.includes('bc_') || k.includes('boundary') || k.includes('vel_')));
        addGroup('bc', 'Boundary Conditions & Kinematics', bcKeys);

        const materialKeys = visibleKeys.filter(k => !assignedKeys.has(k) && (k.includes('rho') || k.includes('gamma') || k.includes('jwl') || k.includes('pressure') || k.includes('temperature') || k.includes('preset') || k.includes('composition') || k.includes('energy') || k.includes('det_')));
        addGroup('material', 'Thermodynamics & Material EOS', materialKeys);

        const otherKeys = visibleKeys.filter(k => !assignedKeys.has(k));
        addGroup('general', 'General & Custom Parameters', otherKeys);

        return groups;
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

        const targetNode = state.nodes.find(n => n.id === nodeId);
        if (targetNode) {
            if (!targetNode.parameters) targetNode.parameters = {};
            targetNode.parameters['material'] = matId;
        }
        this.stateManager.updateNodeParametersInPlace(nodeId, { material: matId });

        const targetModel = this.stateManager.getModelForNode(nodeId) || this.stateManager.getActiveModel();
        if (targetModel) {
            const modelNode = targetModel.nodes.find(n => n.id === nodeId);
            if (modelNode) {
                if (!modelNode.parameters) modelNode.parameters = {};
                modelNode.parameters['material'] = matId;
            }
            this.stateManager.setModelStatus(targetModel.id, 'UNINITIALIZED');
        }
        this.stateManager.pushState(state);
    }

    private createConnectionAccordion(node: Node, state: SimulationState | null): HTMLElement | null {
        const isSolver = ['MPMDomain3D', 'SPHDomain3D', 'MPMDomain2D', 'CFDSolver3D', 'CFDSolver2D', 'CFDSolver'].includes(node.type);
        const isFemDomain = node.type === 'FEMDomain3D';
        const isMesh = isDomainMesh3DNode(node.type) || isDomainMesh2DNode(node.type) || node.type === 'DomainMesh';
        const isCharge = ['Charge3D', 'Charge2D', 'Charge1D'].includes(node.type);
        const isMaterial = node.type === 'Material' || (node.type as string).startsWith('MPMMaterial');
        const isMpmObject = node.type === 'MPMObject3D' || node.type === 'SPHObject3D' || node.type === 'MPMObject2D';
        const isFemObject = node.type === 'FEMObject3D' || node.type === 'LSDynaImporter3D' || node.type === 'FEMBeam3D' || node.type === 'FEMRebar3D';
        const isFemFsiCoupler = node.type === 'FEMFSICoupler3D';
        const isMpmFsiCoupler = node.type === 'FSICoupler3D' || node.type === 'FSICoupler2D';
        const isMarineHarbour = node.type === 'MarineHarbourDomain';

        if (!isSolver && !isFemDomain && !isMesh && !isCharge && !isMaterial && !isMpmObject && !isFemObject && !isFemFsiCoupler && !isMpmFsiCoupler && !isMarineHarbour) {
            return null;
        }

        const sectionId = `conn_${node.id}`;
        let sectionTitle = '🔗 System Topology & Connections';
        if (isFemFsiCoupler || isMpmFsiCoupler) {
            sectionTitle = '🌊 FSI Coupled Solvers & Topology';
        } else if (isMarineHarbour) {
            sectionTitle = '⚓ Marine Harbour & Multi-Physics UNDEX Pipeline';
        } else if (node.type === 'SPHDomain3D') {
            sectionTitle = '🟣 γ-SPH 3D ALE Meshless Pipeline & Topology';
        } else if (isSolver) {
            sectionTitle = '📐 CFD Domain Pipeline & Topology';
        } else if (isCharge) {
            sectionTitle = '💥 High-Explosive Charge Wiring & Target Domain';
        } else if (isMaterial) {
            sectionTitle = '🧪 Material Binding & Pipeline Roles';
        } else if (isFemDomain) {
            sectionTitle = '🏛️ Structural Mesh, Material & FSI Coupling';
        } else if (isMesh) {
            sectionTitle = '⚙️ Solver & Physics Domain Binding';
        } else if (isMpmObject) {
            const objMode = resolveParticleSolverMode(state?.nodes, node, state?.connections);
            sectionTitle = objMode === 'sph' ? '🟣 Target γ-SPH Domain & Seeding' : '🌐 Target MPM Domain & Background Grid';
        } else if (isFemObject) {
            sectionTitle = '🏛️ Target FEM Domain Binding';
        }

        const isCollapsed = this.collapsedAccordions.has(sectionId);
        const accordion = document.createElement('div');
        accordion.className = `property-accordion ${isCollapsed ? 'collapsed' : 'open'}`;

        const header = document.createElement('div');
        header.className = 'accordion-header';
        header.innerHTML = `
            <span class="accordion-caret">${isCollapsed ? '▶' : '▼'}</span>
            <span class="accordion-title">${sectionTitle}</span>
            <span class="accordion-count" style="color: #38bdf8;">(Topology)</span>
        `;
        header.addEventListener('click', () => {
            if (this.collapsedAccordions.has(sectionId)) {
                this.collapsedAccordions.delete(sectionId);
            } else {
                this.collapsedAccordions.add(sectionId);
            }
            this.render(true);
        });
        accordion.appendChild(header);

        if (isCollapsed) return accordion;

        const content = document.createElement('div');
        content.className = 'accordion-content';

        const table = document.createElement('table');
        table.className = 'property-table';

        const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
        const candidateNodes = owningModel ? owningModel.nodes : (state ? state.nodes : []);
        const allProjectNodes = state ? state.nodes : candidateNodes;

        if (isSolver) {
            let currentMeshId = '';
            if (state) {
                const conn = state.connections.find((c: any) =>
                    (c.toNode === node.id && (c.toPort === 'mesh' || c.toPort === 'in' || c.toPort === 'grid')) ||
                    (c.fromNode === node.id && (c.fromPort === 'mesh' || c.fromPort === 'grid'))
                );
                if (conn) {
                    currentMeshId = conn.toNode === node.id ? conn.fromNode : conn.toNode;
                }
            }

            let targetMeshTypes: string[] = ['DomainMesh3D', 'SparseDomainMesh3D'];
            if (node.type === 'CFDSolver2D' || node.type === 'MPMDomain2D') targetMeshTypes = ['DomainMesh2D', 'SparseDomainMesh2D'];
            else if (node.type === 'CFDSolver') targetMeshTypes = ['DomainMesh'];

            const modelMeshNodes = candidateNodes.filter((n: Node) => targetMeshTypes.includes(n.type));
            const otherMeshNodes = allProjectNodes.filter((n: Node) => targetMeshTypes.includes(n.type) && !modelMeshNodes.some(m => m.id === n.id));

            const select = document.createElement('select');
            select.className = 'property-select';
            select.id = `conn-select-${node.id}-mesh`;

            const defOption = document.createElement('option');
            defOption.value = '';
            defOption.textContent = node.type === 'SPHDomain3D' ? '(Auto-Fit Meshless / Use particle_spacing)' : '(None / Disconnected)';
            select.appendChild(defOption);

            modelMeshNodes.forEach((mesh: Node) => {
                const opt = document.createElement('option');
                opt.value = mesh.id;
                const p = mesh.parameters || {};
                const cs = Math.max(1e-6, Number(p.cell_size ?? 0.01));
                const nr2d = p.nr ?? Math.max(1, Math.round((Number(p.max_r ?? 1.0) - Number(p.min_r ?? 0.0)) / cs));
                const nz2d = p.nz ?? Math.max(1, Math.round((Number(p.max_z ?? 1.0) - Number(p.min_z ?? 0.0)) / cs));
                const n1d = p.nx ?? Math.max(1, Math.round(Number(p.domain_radius ?? 1.0) / cs));
                const summary = isDomainMesh3DNode(mesh.type)
                    ? `dx=${cs}m, ${p.nx ?? '?'}x${p.ny ?? '?'}x${p.nz ?? '?'}`
                    : (isDomainMesh2DNode(mesh.type) ? `dx=${cs}m, ${nr2d}x${nz2d}` : `dx=${cs}m, ${n1d} cells`);
                opt.textContent = `${(mesh as any).name || mesh.parameters?.name || mesh.type} [${mesh.id.substring(0, 8)}] (${summary})`;
                if (mesh.id === currentMeshId) opt.selected = true;
                select.appendChild(opt);
            });

            otherMeshNodes.forEach((mesh: Node) => {
                const opt = document.createElement('option');
                opt.value = mesh.id;
                opt.textContent = `[Project] ${(mesh as any).name || mesh.parameters?.name || mesh.type} [${mesh.id.substring(0, 8)}]`;
                if (mesh.id === currentMeshId) opt.selected = true;
                select.appendChild(opt);
            });

            select.addEventListener('change', () => {
                this.syncMeshConnection(node.id, select.value);
                this.render(true);
            });

            table.appendChild(this.createTableRow(node.type === 'SPHDomain3D' ? 'Seeding Bounds / Mesh (Optional)' : 'Background Grid / Mesh', select));

            const connectedMesh = allProjectNodes.find(n => n.id === currentMeshId);
            if (connectedMesh) {
                const meshCounts = resolveMeshCounts(connectedMesh, state ?? undefined);
                table.appendChild(this.createStatRow(node.type === 'SPHDomain3D' ? 'Seeding Bounds Entity (0 B Grid)' : 'Connected Grid Entity', `${(connectedMesh as any).name || connectedMesh.parameters?.name || connectedMesh.type} [${connectedMesh.id.substring(0, 8)}]`, '#38bdf8'));
                if (meshCounts.dimension === '3D') {
                    if (node.type !== 'SPHDomain3D') {
                        table.appendChild(this.createStatRow('Grid Resolution', `${meshCounts.nx} × ${meshCounts.ny} × ${meshCounts.nz} cells (Total: ${meshCounts.totalCells.toLocaleString()})`, '#38bdf8'));
                    }
                    table.appendChild(this.createStatRow(node.type === 'SPHDomain3D' ? 'Reference Seeding Cell (dx)' : 'Cell Size (dx=dy=dz)', `${((meshCounts.cellSize ?? 0.01) * 1000).toFixed(2)} mm`, '#4ec9b0'));
                    table.appendChild(this.createStatRow('Domain Bounds Box', `[${(connectedMesh.parameters?.xmin ?? 0).toFixed(3)} .. ${(connectedMesh.parameters?.xmax ?? 1).toFixed(3)}] × [${(connectedMesh.parameters?.ymin ?? 0).toFixed(3)} .. ${(connectedMesh.parameters?.ymax ?? 1).toFixed(3)}] × [${(connectedMesh.parameters?.zmin ?? 0).toFixed(3)} .. ${(connectedMesh.parameters?.zmax ?? 1).toFixed(3)}] m`, '#cbd5e1'));
                    table.appendChild(this.createStatRow('Domain Box Volume', `${(meshCounts.volume ?? 0).toFixed(4)} m³`, '#cbd5e1'));
                } else if (meshCounts.dimension === '2D') {
                    table.appendChild(this.createStatRow('Grid Resolution', `${meshCounts.nr} × ${meshCounts.nz} cells (Total: ${meshCounts.totalCells.toLocaleString()})`, '#38bdf8'));
                    table.appendChild(this.createStatRow('Cell Size (dr=dz)', `${((meshCounts.cellSize ?? 0.01) * 1000).toFixed(2)} mm`, '#4ec9b0'));
                }
                table.appendChild(this.createStatRow('Connection Port', `Wired: [${connectedMesh.id.substring(0, 8)}:mesh] ➔ [${node.id.substring(0, 8)}:mesh]`, '#4ade80'));
            } else if (node.type === 'SPHDomain3D') {
                const rawDp = Number(node.parameters?.particle_spacing ?? 0);
                const ppc = Math.max(1, Number(node.parameters?.ppc ?? 8));
                const effDpMm = (rawDp > 0 ? rawDp : (0.02 / Math.cbrt(ppc))) * 1000;
                table.appendChild(this.createStatRow('Meshless Spatial Hash', '✅ 3-Level Unbounded Spatial Hash (0 B Volumetric Grid)', '#4ade80'));
                table.appendChild(this.createStatRow('Effective Particle Spacing (dp)', `${effDpMm.toFixed(2)} mm ${rawDp > 0 ? '[Explicit particle_spacing]' : `[Auto dx=20 mm / cbrt(PPC=${ppc})]`}`, '#c084fc'));
            } else {
                table.appendChild(this.createStatRow('Connection Status', '⚠️ No Background Grid Connected (Select from dropdown)', '#f87171'));
                table.appendChild(this.createStatRow('Model Readiness', '❌ INCOMPLETE: Background grid must be defined and connected', '#f87171'));
            }

            const isCFD = node.type === 'CFDSolver' || node.type === 'CFDSolver2D' || node.type === 'CFDSolver3D';
            if (isCFD) {
                // Ambient Air Material row
                let currentAirId = '';
                if (state) {
                    const conn = state.connections.find((c: any) =>
                        (c.toNode === node.id && c.toPort === 'air') ||
                        (c.fromNode === node.id && c.fromPort === 'air')
                    );
                    if (conn) {
                        currentAirId = conn.toNode === node.id ? conn.fromNode : conn.toNode;
                    }
                }
                if (!currentAirId && node.parameters['ambient_air_material']) {
                    currentAirId = node.parameters['ambient_air_material'];
                }

                const modelAirNodes = candidateNodes.filter((n: Node) => n.type === 'Material');
                const otherAirNodes = allProjectNodes.filter((n: Node) => n.type === 'Material' && !modelAirNodes.some(m => m.id === n.id));

                const airSelect = document.createElement('select');
                airSelect.className = 'property-select';
                airSelect.id = `conn-select-${node.id}-air`;

                const defAirOption = document.createElement('option');
                defAirOption.value = '';
                defAirOption.textContent = '(None / Disconnected)';
                airSelect.appendChild(defAirOption);

                modelAirNodes.forEach((mat: Node) => {
                    const opt = document.createElement('option');
                    opt.value = mat.id;
                    const p = mat.parameters || {};
                    const preset = p.preset || p.material_model || 'Material';
                    const summary = p.material_model === 'Ideal Gas' ? `STP Air, P=${p.atm_pressure ?? 101325} Pa` : preset;
                    opt.textContent = `${(mat as any).name || p.name || mat.type} [${mat.id.substring(0, 8)}] (${summary})`;
                    if (mat.id === currentAirId) opt.selected = true;
                    airSelect.appendChild(opt);
                });

                otherAirNodes.forEach((mat: Node) => {
                    const opt = document.createElement('option');
                    opt.value = mat.id;
                    opt.textContent = `[Project] ${(mat as any).name || mat.parameters?.name || mat.type} [${mat.id.substring(0, 8)}]`;
                    if (mat.id === currentAirId) opt.selected = true;
                    airSelect.appendChild(opt);
                });

                airSelect.addEventListener('change', () => {
                    this.syncAirConnection(node.id, airSelect.value);
                    this.render(true);
                });

                table.appendChild(this.createTableRow('Ambient Air Material (air)', airSelect));

                const connectedAir = allProjectNodes.find(n => n.id === currentAirId);
                if (connectedAir) {
                    const p = connectedAir.parameters || {};
                    const isAir = p.material_model === 'Ideal Gas' || p.material_type === 'Air';
                    table.appendChild(this.createStatRow('Assigned Ambient Material', `${(connectedAir as any).name || p.name || connectedAir.type} [${connectedAir.id.substring(0, 8)}] (${p.preset || p.material_model || 'Air'})`, '#4ade80'));
                    if (isAir) {
                        table.appendChild(this.createStatRow('Ambient Atmospheric Pressure', `${((p.atm_pressure ?? 101325) / 1000).toFixed(2)} kPa`, '#4ade80'));
                        table.appendChild(this.createStatRow('Ambient Temperature / Density', `${p.atm_temperature ?? 288.15} K (${(p.density ?? 1.225).toFixed(3)} kg/m³)`, '#4ade80'));
                        table.appendChild(this.createStatRow('Ratio of Specific Heats (γ)', `${p.gamma ?? 1.4}`, '#cbd5e1'));
                    }
                    table.appendChild(this.createStatRow('Ambient Air Port Wiring', `Wired: [${connectedAir.id.substring(0, 8)}:out] ➔ [${node.id.substring(0, 8)}:air]`, '#4ade80'));
                } else {
                    table.appendChild(this.createStatRow('Ambient Air Status', '⚠️ No Ambient Air Connected (Solver will use default standard STP air)', '#f59e0b'));
                }

                // High-Explosive Charge row
                let currentChargeId = '';
                if (state) {
                    const conn = state.connections.find((c: any) =>
                        (c.toNode === node.id && (c.toPort === 'charge' || c.toPort === 'explosive')) ||
                        (c.fromNode === node.id && (c.fromPort === 'charge' || c.fromPort === 'explosive'))
                    );
                    if (conn) {
                        currentChargeId = conn.toNode === node.id ? conn.fromNode : conn.toNode;
                    }
                }
                if (!currentChargeId && node.parameters['explosive_charge']) {
                    currentChargeId = node.parameters['explosive_charge'];
                }

                const targetChargeType = node.type === 'CFDSolver3D' ? 'Charge3D' : (node.type === 'CFDSolver2D' ? 'Charge2D' : 'Charge1D');
                const modelChargeNodes = candidateNodes.filter((n: Node) => n.type === targetChargeType || ['Charge1D', 'Charge2D', 'Charge3D'].includes(n.type));
                const otherChargeNodes = allProjectNodes.filter((n: Node) => ['Charge1D', 'Charge2D', 'Charge3D'].includes(n.type) && !modelChargeNodes.some(m => m.id === n.id));

                const chgSelect = document.createElement('select');
                chgSelect.className = 'property-select';
                chgSelect.id = `conn-select-${node.id}-charge`;

                const defChgOption = document.createElement('option');
                defChgOption.value = '';
                defChgOption.textContent = '(None / Disconnected)';
                chgSelect.appendChild(defChgOption);

                modelChargeNodes.forEach((chg: Node) => {
                    const opt = document.createElement('option');
                    opt.value = chg.id;
                    const p = chg.parameters || {};
                    const mass = p.charge_mass !== undefined ? `${p.charge_mass} kg` : '';
                    const shape = p.charge_shape || 'Sphere';
                    opt.textContent = `${(chg as any).name || p.name || chg.type} [${chg.id.substring(0, 8)}] (${shape}${mass ? ', ' + mass : ''})`;
                    if (chg.id === currentChargeId) opt.selected = true;
                    chgSelect.appendChild(opt);
                });

                otherChargeNodes.forEach((chg: Node) => {
                    const opt = document.createElement('option');
                    opt.value = chg.id;
                    opt.textContent = `[Project] ${(chg as any).name || chg.parameters?.name || chg.type} [${chg.id.substring(0, 8)}]`;
                    if (chg.id === currentChargeId) opt.selected = true;
                    chgSelect.appendChild(opt);
                });

                chgSelect.addEventListener('change', () => {
                    this.syncExplosiveChargeConnection(node.id, chgSelect.value);
                    this.render(true);
                });

                table.appendChild(this.createTableRow('High-Explosive Charge (charge)', chgSelect));

                const connectedCharge = allProjectNodes.find(n => n.id === currentChargeId);
                if (connectedCharge) {
                    const p = connectedCharge.parameters || {};
                    table.appendChild(this.createStatRow('Connected Explosive Charge', `${(connectedCharge as any).name || p.name || connectedCharge.type} [${connectedCharge.id.substring(0, 8)}] (${p.charge_shape || 'Sphere'})`, '#f97316'));
                    table.appendChild(this.createStatRow('Explosive Net Mass', `${Number(p.charge_mass ?? 0.85).toFixed(4)} kg`, '#f97316'));
                    if (p.charge_radius !== undefined) {
                        table.appendChild(this.createStatRow('Charge Radius', `${(Number(p.charge_radius) * 1000).toFixed(1)} mm`, '#cbd5e1'));
                    }
                    table.appendChild(this.createStatRow('Charge Port Wiring', `Wired: [${connectedCharge.id.substring(0, 8)}:out] ➔ [${node.id.substring(0, 8)}:charge]`, '#4ade80'));
                } else {
                    table.appendChild(this.createStatRow('Charge Status', 'ℹ️ No Explosive Charge Connected (Pure gas-dynamics or remapped state)', '#94a3b8'));
                }

                // Detonator Location row (2D and 3D CFD Solvers)
                if (node.type === 'CFDSolver2D' || node.type === 'CFDSolver3D') {
                    const detTypes = node.type === 'CFDSolver3D'
                        ? ['DetonatorLocation3D', 'TriggerLocation3D']
                        : ['DetonatorLocation', 'TriggerLocation'];
                    let currentDetId = '';
                    if (state) {
                        const conn = state.connections.find((c: any) =>
                            (c.toNode === node.id && c.toPort === 'detonator') ||
                            (c.fromNode === node.id && c.fromPort === 'detonator')
                        );
                        if (conn) currentDetId = conn.toNode === node.id ? conn.fromNode : conn.toNode;
                    }
                    const modelDetNodes = candidateNodes.filter((n: Node) => detTypes.includes(n.type));
                    const detSelect = document.createElement('select');
                    detSelect.className = 'property-select';
                    detSelect.id = `conn-select-${node.id}-detonator`;
                    const defDetOpt = document.createElement('option');
                    defDetOpt.value = '';
                    defDetOpt.textContent = '(None / Center Default)';
                    detSelect.appendChild(defDetOpt);
                    modelDetNodes.forEach((det: Node) => {
                        const opt = document.createElement('option');
                        opt.value = det.id;
                        const dp = det.parameters || {};
                        const posStr = node.type === 'CFDSolver3D'
                            ? `(${dp.detonator_x ?? 0}, ${dp.detonator_y ?? 0}, ${dp.detonator_z ?? 0})`
                            : `(r=${dp.detonator_r ?? 0}, z=${dp.detonator_z ?? 0})`;
                        opt.textContent = `${(det as any).name || dp.name || det.type} [${det.id.substring(0, 8)}] ${posStr}`;
                        if (det.id === currentDetId) opt.selected = true;
                        detSelect.appendChild(opt);
                    });
                    detSelect.addEventListener('change', () => {
                        if (!state) return;
                        state.connections = state.connections.filter(c => !(c.toNode === node.id && c.toPort === 'detonator'));
                        if (detSelect.value) {
                            state.connections.push({ fromNode: detSelect.value, fromPort: 'detonator', toNode: node.id, toPort: 'detonator' });
                        }
                        if (owningModel) this.stateManager.setModelStatus(owningModel.id, 'UNINITIALIZED');
                        this.stateManager.pushState(state);
                        this.render(true);
                    });
                    table.appendChild(this.createTableRow('Detonator Location (detonator)', detSelect));

                    // Upstream Remap Source row (2D and 3D CFD Solvers)
                    const remapTypes = node.type === 'CFDSolver3D'
                        ? ['Remap1DTo3DNode', 'Remap2DTo3DNode', 'Remap3DTo3DNode', 'RemapNode']
                        : ['Remap1DTo2DNode', 'RemapNode'];
                    let currentRemapId = '';
                    if (state) {
                        const conn = state.connections.find((c: any) =>
                            c.toNode === node.id && (c.toPort === 'remap' || c.fromPort === 'remap_out')
                        );
                        if (conn) currentRemapId = conn.fromNode;
                    }
                    const modelRemapNodes = candidateNodes.filter((n: Node) => remapTypes.includes(n.type));
                    if (modelRemapNodes.length > 0 || currentRemapId) {
                        const remapSelect = document.createElement('select');
                        remapSelect.className = 'property-select';
                        remapSelect.id = `conn-select-${node.id}-remap`;
                        const defRemapOpt = document.createElement('option');
                        defRemapOpt.value = '';
                        defRemapOpt.textContent = '(None / Direct Init)';
                        remapSelect.appendChild(defRemapOpt);
                        modelRemapNodes.forEach((rm: Node) => {
                            const opt = document.createElement('option');
                            opt.value = rm.id;
                            opt.textContent = `${(rm as any).name || rm.parameters?.name || rm.type} [${rm.id.substring(0, 8)}]`;
                            if (rm.id === currentRemapId) opt.selected = true;
                            remapSelect.appendChild(opt);
                        });
                        remapSelect.addEventListener('change', () => {
                            if (!state) return;
                            state.connections = state.connections.filter(c => !(c.toNode === node.id && (c.toPort === 'remap' || c.fromPort === 'remap_out')));
                            if (remapSelect.value) {
                                state.connections.push({ fromNode: remapSelect.value, fromPort: 'remap_out', toNode: node.id, toPort: 'remap' });
                                const rmNode = state.nodes.find(n => n.id === remapSelect.value);
                                if (rmNode) {
                                    rmNode.parameters = rmNode.parameters || {};
                                    rmNode.parameters['target_solver'] = node.id;
                                }
                            }
                            if (owningModel) this.stateManager.setModelStatus(owningModel.id, 'UNINITIALIZED');
                            this.stateManager.pushState(state);
                            this.render(true);
                        });
                        table.appendChild(this.createTableRow('Upstream Remap Source (remap)', remapSelect));
                    }
                }

                // 2D Rigid Obstacle row (CFDSolver2D)
                if (node.type === 'CFDSolver2D') {
                    let currentObsId = '';
                    if (state) {
                        const conn = state.connections.find((c: any) =>
                            c.toNode === node.id && (c.toPort === 'obstacle' || c.fromPort === 'obstacle')
                        );
                        if (conn) currentObsId = conn.fromNode;
                    }
                    const modelObsNodes = candidateNodes.filter((n: Node) => n.type === 'Obstacle');
                    const obsSelect = document.createElement('select');
                    obsSelect.className = 'property-select';
                    obsSelect.id = `conn-select-${node.id}-obstacle`;
                    const defObsOpt = document.createElement('option');
                    defObsOpt.value = '';
                    defObsOpt.textContent = '(None / No Obstacle)';
                    obsSelect.appendChild(defObsOpt);
                    modelObsNodes.forEach((obs: Node) => {
                        const opt = document.createElement('option');
                        opt.value = obs.id;
                        const op = obs.parameters || {};
                        opt.textContent = `${(obs as any).name || op.name || obs.type} [${obs.id.substring(0, 8)}] (r:[${op.r1 ?? 0.2}..${op.r2 ?? 0.4}], z:[${op.z1 ?? 0.2}..${op.z2 ?? 0.4}])`;
                        if (obs.id === currentObsId) opt.selected = true;
                        obsSelect.appendChild(opt);
                    });
                    obsSelect.addEventListener('change', () => {
                        if (!state) return;
                        state.connections = state.connections.filter(c => !(c.toNode === node.id && (c.toPort === 'obstacle' || c.fromPort === 'obstacle')));
                        if (obsSelect.value) {
                            state.connections.push({ fromNode: obsSelect.value, fromPort: 'obstacle', toNode: node.id, toPort: 'obstacle' });
                        }
                        if (owningModel) this.stateManager.setModelStatus(owningModel.id, 'UNINITIALIZED');
                        this.stateManager.pushState(state);
                        this.render(true);
                    });
                    table.appendChild(this.createTableRow('2D Rigid Obstacle (obstacle)', obsSelect));
                }
            }

            // Coupled FSI Coupler row for solvers
            let candidateCouplerTypes: string[] = [];
            let solverOutPort = 'telemetry';
            let couplerPort = 'cfd';
            if (node.type === 'CFDSolver3D') {
                candidateCouplerTypes = ['FEMFSICoupler3D', 'FSICoupler3D'];
                solverOutPort = 'telemetry';
                couplerPort = 'cfd';
            } else if (node.type === 'CFDSolver2D') {
                candidateCouplerTypes = ['FSICoupler2D'];
                solverOutPort = 'telemetry';
                couplerPort = 'cfd';
            } else if (node.type === 'MPMDomain3D') {
                candidateCouplerTypes = ['FSICoupler3D'];
                solverOutPort = 'mpm_out';
                couplerPort = 'mpm';
            } else if (node.type === 'MPMDomain2D') {
                candidateCouplerTypes = ['FSICoupler2D'];
                solverOutPort = 'mpm_out';
                couplerPort = 'mpm';
            }

            if (candidateCouplerTypes.length > 0) {
                const modelCouplers = candidateNodes.filter((n: Node) => candidateCouplerTypes.includes(n.type));
                const otherCouplers = allProjectNodes.filter((n: Node) => candidateCouplerTypes.includes(n.type) && !modelCouplers.some(m => m.id === n.id));

                let currentCouplerId = '';
                if (state) {
                    const cConn = state.connections.find((c: any) =>
                        (c.fromNode === node.id && (c.toPort === couplerPort || c.toPort === 'cfd_solver' || c.toPort === 'fem_domain' || c.toPort === 'mpm_domain')) ||
                        (c.toNode === node.id && (c.fromPort === couplerPort))
                    );
                    if (cConn) currentCouplerId = cConn.fromNode === node.id ? cConn.toNode : cConn.fromNode;
                }

                const couplerSelect = document.createElement('select');
                couplerSelect.className = 'property-select';
                couplerSelect.id = `conn-select-${node.id}-coupler`;

                const defCouplerOption = document.createElement('option');
                defCouplerOption.value = '';
                defCouplerOption.textContent = '(None / Standalone Mode)';
                couplerSelect.appendChild(defCouplerOption);

                modelCouplers.forEach((cNode: Node) => {
                    const opt = document.createElement('option');
                    opt.value = cNode.id;
                    opt.textContent = `${(cNode as any).name || cNode.parameters?.name || cNode.type} [${cNode.id.substring(0, 8)}]`;
                    if (cNode.id === currentCouplerId) opt.selected = true;
                    couplerSelect.appendChild(opt);
                });

                otherCouplers.forEach((cNode: Node) => {
                    const opt = document.createElement('option');
                    opt.value = cNode.id;
                    opt.textContent = `[Project] ${(cNode as any).name || cNode.parameters?.name || cNode.type} [${cNode.id.substring(0, 8)}]`;
                    if (cNode.id === currentCouplerId) opt.selected = true;
                    couplerSelect.appendChild(opt);
                });

                couplerSelect.addEventListener('change', () => {
                    this.syncSolverCouplerConnection(node.id, couplerSelect.value, solverOutPort, couplerPort);
                    this.render(true);
                });

                table.appendChild(this.createTableRow('Coupled FSI Coupler', couplerSelect));

                const connectedCoupler = allProjectNodes.find(n => n.id === currentCouplerId);
                if (connectedCoupler) {
                    table.appendChild(this.createStatRow('Bound FSI Coupler', `${(connectedCoupler as any).name || connectedCoupler.parameters?.name || connectedCoupler.type} [${connectedCoupler.id.substring(0, 8)}]`, '#38bdf8'));
                    table.appendChild(this.createStatRow('Coupling Mode', 'Two-Way Coupled Fluid-Structure Interaction Active', '#4ade80'));
                } else {
                    table.appendChild(this.createStatRow('Coupling Mode', 'Standalone Uncoupled Simulation', '#94a3b8'));
                }
            }
        } else if (isMarineHarbour) {
            // 1. Eulerian Background Grid / Mesh
            let currentMeshId = '';
            if (state) {
                const conn = state.connections.find((c: any) =>
                    (c.toNode === node.id && (c.toPort === 'mesh' || c.toPort === 'in' || c.toPort === 'grid')) ||
                    (c.fromNode === node.id && (c.fromPort === 'mesh' || c.fromPort === 'grid'))
                );
                if (conn) {
                    currentMeshId = conn.toNode === node.id ? conn.fromNode : conn.toNode;
                }
            }

            const targetMeshTypes = ['DomainMesh3D', 'SparseDomainMesh3D'];
            const modelMeshNodes = candidateNodes.filter((n: Node) => targetMeshTypes.includes(n.type));
            const otherMeshNodes = allProjectNodes.filter((n: Node) => targetMeshTypes.includes(n.type) && !modelMeshNodes.some(m => m.id === n.id));

            const meshSelect = document.createElement('select');
            meshSelect.className = 'property-select';
            meshSelect.id = `conn-select-${node.id}-mesh`;

            const defMeshOption = document.createElement('option');
            defMeshOption.value = '';
            defMeshOption.textContent = '(None / Disconnected)';
            meshSelect.appendChild(defMeshOption);

            modelMeshNodes.forEach((mesh: Node) => {
                const opt = document.createElement('option');
                opt.value = mesh.id;
                const p = mesh.parameters || {};
                const summary = `dx=${p.cell_size ?? 0.01}m, ${p.nx ?? '?'}x${p.ny ?? '?'}x${p.nz ?? '?'}`;
                opt.textContent = `${(mesh as any).name || mesh.parameters?.name || mesh.type} [${mesh.id.substring(0, 8)}] (${summary})`;
                if (mesh.id === currentMeshId) opt.selected = true;
                meshSelect.appendChild(opt);
            });

            otherMeshNodes.forEach((mesh: Node) => {
                const opt = document.createElement('option');
                opt.value = mesh.id;
                opt.textContent = `[Project] ${(mesh as any).name || mesh.parameters?.name || mesh.type} [${mesh.id.substring(0, 8)}]`;
                if (mesh.id === currentMeshId) opt.selected = true;
                meshSelect.appendChild(opt);
            });

            if (currentMeshId && !modelMeshNodes.some(m => m.id === currentMeshId) && !otherMeshNodes.some(m => m.id === currentMeshId)) {
                const fallbackNode = allProjectNodes.find(n => n.id === currentMeshId);
                const opt = document.createElement('option');
                opt.value = currentMeshId;
                opt.textContent = fallbackNode ? `${(fallbackNode as any).name || fallbackNode.parameters?.name || fallbackNode.type} [${currentMeshId.substring(0, 8)}]` : `Current [${currentMeshId}]`;
                opt.selected = true;
                meshSelect.appendChild(opt);
            }

            meshSelect.addEventListener('change', () => {
                this.syncMeshConnection(node.id, meshSelect.value);
                this.render(true);
            });

            table.appendChild(this.createTableRow('Eulerian Background Grid (mesh)', meshSelect));

            // 2. Ambient Atmospheric Air Material
            const matNodes = candidateNodes.filter((n: Node) => n.type === 'Material');
            const otherMatNodes = allProjectNodes.filter((n: Node) => n.type === 'Material' && !matNodes.some(m => m.id === n.id));

            let currentAirId = node.parameters['ambient_air_material'] || '';
            if (!currentAirId && state) {
                const conn = state.connections.find((c: any) =>
                    (c.toNode === node.id && (c.toPort === 'air' || c.toPort === 'ambient_air')) ||
                    (c.fromNode === node.id && (c.fromPort === 'air' || c.fromPort === 'ambient_air'))
                );
                if (conn) currentAirId = conn.toNode === node.id ? conn.fromNode : conn.toNode;
            }

            const airSelect = document.createElement('select');
            airSelect.className = 'property-select';
            airSelect.id = `conn-select-${node.id}-air`;

            const defAirOption = document.createElement('option');
            defAirOption.value = '';
            defAirOption.textContent = '(None / Disconnected)';
            airSelect.appendChild(defAirOption);

            matNodes.forEach((mat: Node) => {
                const opt = document.createElement('option');
                opt.value = mat.id;
                const p = mat.parameters || {};
                const preset = p.preset || p.material_model || 'Material';
                opt.textContent = `${(mat as any).name || p.name || mat.type} [${mat.id.substring(0, 8)}] (${preset})`;
                if (mat.id === currentAirId) opt.selected = true;
                airSelect.appendChild(opt);
            });

            otherMatNodes.forEach((mat: Node) => {
                const opt = document.createElement('option');
                opt.value = mat.id;
                opt.textContent = `[Project] ${(mat as any).name || mat.parameters?.name || mat.type} [${mat.id.substring(0, 8)}]`;
                if (mat.id === currentAirId) opt.selected = true;
                airSelect.appendChild(opt);
            });

            if (currentAirId && !matNodes.some(m => m.id === currentAirId) && !otherMatNodes.some(m => m.id === currentAirId)) {
                const fallbackNode = allProjectNodes.find(n => n.id === currentAirId);
                const opt = document.createElement('option');
                opt.value = currentAirId;
                opt.textContent = fallbackNode ? `${(fallbackNode as any).name || fallbackNode.parameters?.name || fallbackNode.type} [${currentAirId.substring(0, 8)}]` : `Current [${currentAirId}]`;
                opt.selected = true;
                airSelect.appendChild(opt);
            }

            airSelect.addEventListener('change', () => {
                this.syncAirConnection(node.id, airSelect.value);
                this.render(true);
            });

            table.appendChild(this.createTableRow('Ambient Air Material (air)', airSelect));

            // 3. Compressible Seawater Material (Tait Water)
            let currentWaterId = node.parameters['seawater_material'] || node.parameters['water_material'] || '';
            if (!currentWaterId && state) {
                const conn = state.connections.find((c: any) =>
                    (c.toNode === node.id && (c.toPort === 'water' || c.toPort === 'seawater')) ||
                    (c.fromNode === node.id && (c.fromPort === 'water' || c.fromPort === 'seawater'))
                );
                if (conn) currentWaterId = conn.toNode === node.id ? conn.fromNode : conn.toNode;
            }

            const waterSelect = document.createElement('select');
            waterSelect.className = 'property-select';
            waterSelect.id = `conn-select-${node.id}-water`;

            const defWaterOption = document.createElement('option');
            defWaterOption.value = '';
            defWaterOption.textContent = '(None / Disconnected)';
            waterSelect.appendChild(defWaterOption);

            matNodes.forEach((mat: Node) => {
                const opt = document.createElement('option');
                opt.value = mat.id;
                const p = mat.parameters || {};
                const preset = p.preset || p.material_model || 'Material';
                const summary = p.material_model === 'Tait Water' ? `Tait Water, B=${p.tait_B ?? 3.039e8} Pa` : preset;
                opt.textContent = `${(mat as any).name || p.name || mat.type} [${mat.id.substring(0, 8)}] (${summary})`;
                if (mat.id === currentWaterId) opt.selected = true;
                waterSelect.appendChild(opt);
            });

            otherMatNodes.forEach((mat: Node) => {
                const opt = document.createElement('option');
                opt.value = mat.id;
                opt.textContent = `[Project] ${(mat as any).name || mat.parameters?.name || mat.type} [${mat.id.substring(0, 8)}]`;
                if (mat.id === currentWaterId) opt.selected = true;
                waterSelect.appendChild(opt);
            });

            if (currentWaterId && !matNodes.some(m => m.id === currentWaterId) && !otherMatNodes.some(m => m.id === currentWaterId)) {
                const fallbackNode = allProjectNodes.find(n => n.id === currentWaterId);
                const opt = document.createElement('option');
                opt.value = currentWaterId;
                opt.textContent = fallbackNode ? `${(fallbackNode as any).name || fallbackNode.parameters?.name || fallbackNode.type} [${currentWaterId.substring(0, 8)}]` : `Current [${currentWaterId}]`;
                opt.selected = true;
                waterSelect.appendChild(opt);
            }

            waterSelect.addEventListener('change', () => {
                this.syncWaterConnection(node.id, waterSelect.value);
                this.render(true);
            });

            table.appendChild(this.createTableRow('Seawater Material (water)', waterSelect));

            // 4. Seabed Foundation Geotechnical Material
            let currentSeabedId = node.parameters['seabed_foundation'] || '';
            if (!currentSeabedId && state) {
                const conn = state.connections.find((c: any) =>
                    (c.toNode === node.id && c.toPort === 'seabed') ||
                    (c.fromNode === node.id && c.fromPort === 'seabed')
                );
                if (conn) currentSeabedId = conn.toNode === node.id ? conn.fromNode : conn.toNode;
            }

            const seabedSelect = document.createElement('select');
            seabedSelect.className = 'property-select';
            seabedSelect.id = `conn-select-${node.id}-seabed`;

            const defSeabedOption = document.createElement('option');
            defSeabedOption.value = '';
            defSeabedOption.textContent = '(None / Disconnected)';
            seabedSelect.appendChild(defSeabedOption);

            matNodes.forEach((mat: Node) => {
                const opt = document.createElement('option');
                opt.value = mat.id;
                const p = mat.parameters || {};
                const preset = p.preset || p.material_model || 'Material';
                opt.textContent = `${(mat as any).name || p.name || mat.type} [${mat.id.substring(0, 8)}] (${preset})`;
                if (mat.id === currentSeabedId) opt.selected = true;
                seabedSelect.appendChild(opt);
            });

            otherMatNodes.forEach((mat: Node) => {
                const opt = document.createElement('option');
                opt.value = mat.id;
                opt.textContent = `[Project] ${(mat as any).name || mat.parameters?.name || mat.type} [${mat.id.substring(0, 8)}]`;
                if (mat.id === currentSeabedId) opt.selected = true;
                seabedSelect.appendChild(opt);
            });

            if (currentSeabedId && !matNodes.some(m => m.id === currentSeabedId) && !otherMatNodes.some(m => m.id === currentSeabedId)) {
                const fallbackNode = allProjectNodes.find(n => n.id === currentSeabedId);
                const opt = document.createElement('option');
                opt.value = currentSeabedId;
                opt.textContent = fallbackNode ? `${(fallbackNode as any).name || fallbackNode.parameters?.name || fallbackNode.type} [${currentSeabedId.substring(0, 8)}]` : `Current [${currentSeabedId}]`;
                opt.selected = true;
                seabedSelect.appendChild(opt);
            }

            seabedSelect.addEventListener('change', () => {
                this.syncSeabedConnection(node.id, seabedSelect.value);
                this.render(true);
            });

            table.appendChild(this.createTableRow('Seabed Geotechnical Material (seabed)', seabedSelect));

            // 5. High-Explosive Charge (charge)
            let currentChargeId = node.parameters['explosive_charge'] || '';
            if (!currentChargeId && state) {
                const conn = state.connections.find((c: any) =>
                    (c.toNode === node.id && (c.toPort === 'charge' || c.toPort === 'explosive')) ||
                    (c.fromNode === node.id && (c.fromPort === 'charge' || c.fromPort === 'explosive'))
                );
                if (conn) currentChargeId = conn.toNode === node.id ? conn.fromNode : conn.toNode;
            }

            const modelChargeNodes = candidateNodes.filter((n: Node) => n.type === 'Charge3D');
            const otherChargeNodes = allProjectNodes.filter((n: Node) => n.type === 'Charge3D' && !modelChargeNodes.some(m => m.id === n.id));

            const chgSelect = document.createElement('select');
            chgSelect.className = 'property-select';
            chgSelect.id = `conn-select-${node.id}-charge`;

            const defChgOption = document.createElement('option');
            defChgOption.value = '';
            defChgOption.textContent = '(None / Disconnected)';
            chgSelect.appendChild(defChgOption);

            modelChargeNodes.forEach((chg: Node) => {
                const opt = document.createElement('option');
                opt.value = chg.id;
                const p = chg.parameters || {};
                opt.textContent = `${(chg as any).name || p.name || chg.type} [${chg.id.substring(0, 8)}] (${p.charge_shape || 'Sphere'}, ${p.charge_mass ?? 0.85} kg)`;
                if (chg.id === currentChargeId) opt.selected = true;
                chgSelect.appendChild(opt);
            });

            otherChargeNodes.forEach((chg: Node) => {
                const opt = document.createElement('option');
                opt.value = chg.id;
                opt.textContent = `[Project] ${(chg as any).name || chg.parameters?.name || chg.type} [${chg.id.substring(0, 8)}]`;
                if (chg.id === currentChargeId) opt.selected = true;
                chgSelect.appendChild(opt);
            });

            if (currentChargeId && !modelChargeNodes.some(m => m.id === currentChargeId) && !otherChargeNodes.some(m => m.id === currentChargeId)) {
                const fallbackNode = allProjectNodes.find(n => n.id === currentChargeId);
                const opt = document.createElement('option');
                opt.value = currentChargeId;
                opt.textContent = fallbackNode ? `${(fallbackNode as any).name || fallbackNode.parameters?.name || fallbackNode.type} [${currentChargeId.substring(0, 8)}]` : `Current [${currentChargeId}]`;
                opt.selected = true;
                chgSelect.appendChild(opt);
            }

            chgSelect.addEventListener('change', () => {
                this.syncExplosiveChargeConnection(node.id, chgSelect.value);
                this.render(true);
            });

            table.appendChild(this.createTableRow('High-Explosive Charge (charge)', chgSelect));

            // 6. Connected Detonators / Triggers
            let currentDetId = node.parameters['connected_detonators'] || '';
            if (!currentDetId && state) {
                const conn = state.connections.find((c: any) =>
                    (c.toNode === node.id && (c.toPort === 'detonator' || c.toPort === 'trigger')) ||
                    (c.fromNode === node.id && (c.fromPort === 'detonator' || c.fromPort === 'trigger'))
                );
                if (conn) currentDetId = conn.toNode === node.id ? conn.fromNode : conn.toNode;
            }

            const modelDetNodes = candidateNodes.filter((n: Node) => n.type === 'DetonatorLocation3D' || n.type === 'TriggerLocation3D');
            const otherDetNodes = allProjectNodes.filter((n: Node) => (n.type === 'DetonatorLocation3D' || n.type === 'TriggerLocation3D') && !modelDetNodes.some(m => m.id === n.id));

            const detSelect = document.createElement('select');
            detSelect.className = 'property-select';
            detSelect.id = `conn-select-${node.id}-detonator`;

            const defDetOption = document.createElement('option');
            defDetOption.value = '';
            defDetOption.textContent = '(None / Disconnected)';
            detSelect.appendChild(defDetOption);

            modelDetNodes.forEach((det: Node) => {
                const opt = document.createElement('option');
                opt.value = det.id;
                opt.textContent = `${(det as any).name || det.parameters?.name || det.type} [${det.id.substring(0, 8)}]`;
                if (det.id === currentDetId) opt.selected = true;
                detSelect.appendChild(opt);
            });

            otherDetNodes.forEach((det: Node) => {
                const opt = document.createElement('option');
                opt.value = det.id;
                opt.textContent = `[Project] ${(det as any).name || det.parameters?.name || det.type} [${det.id.substring(0, 8)}]`;
                if (det.id === currentDetId) opt.selected = true;
                detSelect.appendChild(opt);
            });

            if (currentDetId && !modelDetNodes.some(m => m.id === currentDetId) && !otherDetNodes.some(m => m.id === currentDetId)) {
                const fallbackNode = allProjectNodes.find(n => n.id === currentDetId);
                const opt = document.createElement('option');
                opt.value = currentDetId;
                opt.textContent = fallbackNode ? `${(fallbackNode as any).name || fallbackNode.parameters?.name || fallbackNode.type} [${currentDetId.substring(0, 8)}]` : `Current [${currentDetId}]`;
                opt.selected = true;
                detSelect.appendChild(opt);
            }

            detSelect.addEventListener('change', () => {
                this.syncDetonatorConnection(node.id, detSelect.value);
                this.render(true);
            });

            table.appendChild(this.createTableRow('Connected Detonator (detonator)', detSelect));
        } else if (isMesh) {
            if (isDomainMesh3DNode(node.type) || isDomainMesh2DNode(node.type)) {
                const isSparse = node.type === 'SparseDomainMesh3D' || node.type === 'SparseDomainMesh2D';
                if (isSparse || this.stateManager.isMeshSparseSupported(node.id)) {
                    const toggleBtn = document.createElement('button');
                    toggleBtn.className = 'property-action-btn';
                    toggleBtn.style.cssText = `width: 100%; padding: 5px 10px; border-radius: 4px; border: 1px solid ${isSparse ? '#0ea5e9' : '#475569'}; background: ${isSparse ? 'rgba(14, 165, 233, 0.16)' : 'rgba(30, 41, 59, 0.8)'}; color: ${isSparse ? '#38bdf8' : '#e2e8f0'}; cursor: pointer; font-size: 11px; font-weight: 600;`;
                    toggleBtn.textContent = isSparse
                        ? '⚡ Sparse Tile Block Grid (Click to Switch to Dense)'
                        : '▦ Dense Uniform Grid (Click to Switch to Sparse)';
                    toggleBtn.addEventListener('click', () => {
                        this.stateManager.toggleMeshSparsity(node.id);
                        this.render(true);
                    });
                    table.appendChild(this.createTableRow('Grid Storage Mode', toggleBtn));
                }
            }

            let currentSolverId = '';
            if (state) {
                const conn = state.connections.find((c: any) =>
                    (c.fromNode === node.id && (c.fromPort === 'mesh' || c.toPort === 'mesh')) ||
                    (c.toNode === node.id && (c.toPort === 'mesh' || c.fromPort === 'mesh'))
                );
                if (conn) {
                    currentSolverId = conn.fromNode === node.id ? conn.toNode : conn.fromNode;
                }
            }

            const is2D = isDomainMesh2DNode(node.type) || node.parameters?.dimension === '2D';
            const targetSolverTypes: string[] = isDomainMesh3DNode(node.type)
                ? ['MPMDomain3D', 'SPHDomain3D', 'CFDSolver3D', 'FEMDomain3D', 'MarineHarbourDomain']
                : (is2D ? ['MPMDomain2D', 'CFDSolver2D'] : ['CFDSolver']);

            const modelSolverNodes = candidateNodes.filter((n: Node) => targetSolverTypes.includes(n.type));
            const otherSolverNodes = allProjectNodes.filter((n: Node) => targetSolverTypes.includes(n.type) && !modelSolverNodes.some(m => m.id === n.id));

            const select = document.createElement('select');
            select.className = 'property-select';
            select.id = `conn-select-${node.id}-solver`;

            const defOption = document.createElement('option');
            defOption.value = '';
            defOption.textContent = '(None / Disconnected)';
            select.appendChild(defOption);

            modelSolverNodes.forEach((solver: Node) => {
                const opt = document.createElement('option');
                opt.value = solver.id;
                opt.textContent = `${(solver as any).name || solver.parameters?.name || solver.type} [${solver.id.substring(0, 8)}]`;
                if (solver.id === currentSolverId) opt.selected = true;
                select.appendChild(opt);
            });

            otherSolverNodes.forEach((solver: Node) => {
                const opt = document.createElement('option');
                opt.value = solver.id;
                opt.textContent = `[Project] ${(solver as any).name || solver.parameters?.name || solver.type} [${solver.id.substring(0, 8)}]`;
                if (solver.id === currentSolverId) opt.selected = true;
                select.appendChild(opt);
            });

            if (currentSolverId && !modelSolverNodes.some(n => n.id === currentSolverId) && !otherSolverNodes.some(n => n.id === currentSolverId)) {
                const wiredSolver = allProjectNodes.find((n: Node) => n.id === currentSolverId);
                if (wiredSolver) {
                    const opt = document.createElement('option');
                    opt.value = wiredSolver.id;
                    opt.textContent = `${(wiredSolver as any).name || wiredSolver.parameters?.name || wiredSolver.type} [${wiredSolver.id.substring(0, 8)}]`;
                    opt.selected = true;
                    select.appendChild(opt);
                }
            }

            select.addEventListener('change', () => {
                this.syncMeshTargetConnection(node.id, select.value);
                this.render(true);
            });

            table.appendChild(this.createTableRow('Connected Solver / Domain', select));

            const connectedSolver = allProjectNodes.find(n => n.id === currentSolverId);
            if (connectedSolver) {
                table.appendChild(this.createStatRow('Bound Solver Entity', `${(connectedSolver as any).name || connectedSolver.parameters?.name || connectedSolver.type} [${connectedSolver.id.substring(0, 8)}]`, '#38bdf8'));
                if (connectedSolver.type === 'MPMDomain3D' || connectedSolver.type === 'MPMDomain2D') {
                    const ppc = connectedSolver.parameters?.ppc ?? 8;
                    const scheme = connectedSolver.parameters?.space_time_scheme ?? 'Leapfrog';
                    table.appendChild(this.createStatRow('MPM Formulation', `PPC = ${ppc} · Scheme = ${scheme}`, '#c084fc'));
                } else if (connectedSolver.type === 'SPHDomain3D') {
                    const ppc = connectedSolver.parameters?.ppc ?? 8;
                    const aleMode = connectedSolver.parameters?.ale_mode ?? 'ALE Shift';
                    table.appendChild(this.createStatRow('γ-SPH 3D ALE Formulation', `PPC = ${ppc} · Mode = ${aleMode} (0 B Volumetric Grid)`, '#a78bfa'));
                } else if (connectedSolver.type === 'CFDSolver3D' || connectedSolver.type === 'CFDSolver2D' || connectedSolver.type === 'CFDSolver') {
                    const cfl = connectedSolver.parameters?.cfl ?? 0.6;
                    const scheme = connectedSolver.parameters?.space_time_scheme || 'ADER-2';
                    table.appendChild(this.createStatRow('CFD Formulation', `CFL = ${cfl} · Scheme = ${scheme}`, '#38bdf8'));
                }
                table.appendChild(this.createStatRow('Connection Port', `Wired: [${node.id.substring(0, 8)}:mesh] ➔ [${connectedSolver.id.substring(0, 8)}:mesh]`, '#4ade80'));
            } else {
                table.appendChild(this.createStatRow('Connection Status', '⚠️ Not Bound to Any Solver (Select from dropdown)', '#eab308'));
            }
        } else if (isMpmObject) {
            let currentDomainId = '';
            if (state) {
                const conn = state.connections.find((c: any) =>
                    (c.fromNode === node.id && (c.toPort === 'objects' || c.toPort === 'mpm_objects' || c.toPort === 'in')) ||
                    (c.toNode === node.id && c.toPort === 'objects')
                );
                if (conn) {
                    currentDomainId = conn.fromNode === node.id ? conn.toNode : conn.fromNode;
                }
            }

            const validDomainTypes = (node.type === 'MPMObject3D' || node.type === 'SPHObject3D')
                ? ['MPMDomain3D', 'SPHDomain3D']
                : ['MPMDomain2D'];
            const modelDomainNodes = candidateNodes.filter((n: Node) => validDomainTypes.includes(n.type));
            const otherDomainNodes = allProjectNodes.filter((n: Node) => validDomainTypes.includes(n.type) && !modelDomainNodes.some(m => m.id === n.id));

            const select = document.createElement('select');
            select.className = 'property-select';
            select.id = `conn-select-${node.id}-domain`;

            const defOption = document.createElement('option');
            defOption.value = '';
            defOption.textContent = '(None / Disconnected)';
            select.appendChild(defOption);

            modelDomainNodes.forEach((domain: Node) => {
                const opt = document.createElement('option');
                opt.value = domain.id;
                const p = domain.parameters || {};
                opt.textContent = `${(domain as any).name || domain.parameters?.name || domain.type} [${domain.id.substring(0, 8)}] (PPC=${p.ppc ?? 8})`;
                if (domain.id === currentDomainId) opt.selected = true;
                select.appendChild(opt);
            });

            otherDomainNodes.forEach((domain: Node) => {
                const opt = document.createElement('option');
                opt.value = domain.id;
                opt.textContent = `[Project] ${(domain as any).name || domain.parameters?.name || domain.type} [${domain.id.substring(0, 8)}]`;
                if (domain.id === currentDomainId) opt.selected = true;
                select.appendChild(opt);
            });

            select.addEventListener('change', () => {
                this.syncObjectDomainConnection(node.id, select.value);
                this.render(true);
            });

            table.appendChild(this.createTableRow(node.type === 'SPHObject3D' ? 'Target γ-SPH / MPM Domain' : 'Target MPM / γ-SPH Domain', select));

            const connectedDomain = allProjectNodes.find(n => n.id === currentDomainId);
            if (connectedDomain) {
                const isSphDom = connectedDomain.type === 'SPHDomain3D';
                const domainPpc = Number(connectedDomain.parameters?.ppc ?? 8);
                const domainScheme = isSphDom
                    ? `${connectedDomain.parameters?.ale_mode ?? 'ALE Shift'} · ${connectedDomain.parameters?.time_integrator ?? 'Symplectic Leapfrog'}`
                    : (connectedDomain.parameters?.space_time_scheme ?? 'Leapfrog');
                table.appendChild(this.createStatRow(isSphDom ? 'Assigned γ-SPH Domain' : 'Assigned MPM Domain', `${(connectedDomain as any).name || connectedDomain.parameters?.name || connectedDomain.type} [${connectedDomain.id.substring(0, 8)}]`, '#c084fc'));
                table.appendChild(this.createStatRow('Domain Discretization', `PPC = ${domainPpc} · Scheme = ${domainScheme}`, '#c084fc'));

                let domainMeshConn = state?.connections.find((c: any) =>
                    (c.toNode === connectedDomain.id && (c.toPort === 'mesh' || c.toPort === 'in' || c.toPort === 'grid')) ||
                    (c.fromNode === connectedDomain.id && (c.fromPort === 'mesh' || c.fromPort === 'grid'))
                );
                let domainMeshId = domainMeshConn ? (domainMeshConn.toNode === connectedDomain.id ? domainMeshConn.fromNode : domainMeshConn.toNode) : '';
                let domainMeshNode = domainMeshId ? allProjectNodes.find(n => n.id === domainMeshId) : null;

                if (domainMeshNode) {
                    const p = domainMeshNode.parameters || {};
                    const cellSize = Number(p.cell_size ?? 0.01);
                    table.appendChild(this.createStatRow(isSphDom ? 'Seeding Bounds Entity (0 B Grid)' : 'Associated Background Grid', `${(domainMeshNode as any).name || domainMeshNode.parameters?.name || domainMeshNode.type} [${domainMeshNode.id.substring(0, 8)}]`, '#38bdf8'));
                    table.appendChild(this.createStatRow('Grid Cell Spacing (dx)', `dx = ${(cellSize * 1000).toFixed(2)} mm`, '#4ec9b0'));

                    const effPpcRes = resolveParticlePpc(node.parameters?.ppc, domainPpc, node.type === 'MPMObject2D');
                    const effPpc = effPpcRes.ppc;
                    const isPerObj = effPpcRes.source === 'object';
                    const effDistRes = resolveParticleDistribution(node.parameters?.particle_distribution, connectedDomain.parameters?.particle_distribution);
                    const effFillRes = resolveBoundaryFilling(node.parameters?.boundary_filling, connectedDomain.parameters?.boundary_filling);
                    const is3dObj = node.type === 'MPMObject3D' || node.type === 'SPHObject3D';
                    const explicitDp = isSphDom ? Number(connectedDomain.parameters?.particle_spacing ?? 0) : 0;
                    const pSpacing = (explicitDp > 0 ? explicitDp : (cellSize / (is3dObj ? Math.cbrt(effPpc) : Math.sqrt(effPpc)))) * 1000;
                    table.appendChild(this.createStatRow('Particle Sampling Spacing', `~${pSpacing.toFixed(2)} mm (${effPpc} particles/cell ${isPerObj ? '[Per-Object Override]' : '[Domain Default]'})`, '#4ec9b0'));
                    table.appendChild(this.createStatRow('Effective Lattice Seeding', `${effDistRes.distribution} (${effDistRes.source === 'object' ? 'Override' : 'Domain'}) · ${effFillRes.filling} (${effFillRes.source === 'object' ? 'Override' : 'Domain'})`, '#c084fc'));

                    if (is3dObj && isDomainMesh3DNode(domainMeshNode.type)) {
                        const gxMin = Number(p.xmin ?? 0.0);
                        const gxMax = Number(p.xmax ?? 1.0);
                        const gyMin = Number(p.ymin ?? 0.0);
                        const gyMax = Number(p.ymax ?? 1.0);
                        const gzMin = Number(p.zmin ?? 0.0);
                        const gzMax = Number(p.zmax ?? 1.0);
                        table.appendChild(this.createStatRow('Grid Domain Bounds Box', `[${gxMin.toFixed(2)}..${gxMax.toFixed(2)}] × [${gyMin.toFixed(2)}..${gyMax.toFixed(2)}] × [${gzMin.toFixed(2)}..${gzMax.toFixed(2)}] m`, '#cbd5e1'));

                        const shape = node.parameters?.shape_type || node.parameters?.shape || 'Box';
                        const px = Number(node.parameters?.pos_x ?? 0.5);
                        const py = Number(node.parameters?.pos_y ?? 0.5);
                        const pz = Number(node.parameters?.pos_z ?? 0.5);
                        let oxMin = px, oxMax = px, oyMin = py, oyMax = py, ozMin = pz, ozMax = pz;

                        if (shape === 'Sphere') {
                            const r = Number(node.parameters?.radius ?? 0.1);
                            oxMin = px - r; oxMax = px + r;
                            oyMin = py - r; oyMax = py + r;
                            ozMin = pz - r; ozMax = pz + r;
                        } else if (shape === 'Cylinder') {
                            const r = Number(node.parameters?.radius ?? 0.1);
                            const h = Number(node.parameters?.height ?? 0.2);
                            oxMin = px - r; oxMax = px + r;
                            oyMin = py - r; oyMax = py + r;
                            ozMin = pz - h / 2; ozMax = pz + h / 2;
                        } else {
                            const sx = Number(node.parameters?.size_x ?? 0.2);
                            const sy = Number(node.parameters?.size_y ?? 0.2);
                            const sz = Number(node.parameters?.size_z ?? 0.2);
                            oxMin = px - sx / 2; oxMax = px + sx / 2;
                            oyMin = py - sy / 2; oyMax = py + sy / 2;
                            ozMin = pz - sz / 2; ozMax = pz + sz / 2;
                        }

                        const fits = oxMin >= gxMin - 1e-5 && oxMax <= gxMax + 1e-5 &&
                                     oyMin >= gyMin - 1e-5 && oyMax <= gyMax + 1e-5 &&
                                     ozMin >= gzMin - 1e-5 && ozMax <= gzMax + 1e-5;

                        if (fits) {
                            table.appendChild(this.createStatRow('Domain Containment', '✅ Object fits entirely inside domain bounds', '#4ade80'));
                        } else {
                            table.appendChild(this.createStatRow('Domain Containment', '⚠️ Warning: Object bounds extend outside domain box!', '#f87171'));
                        }
                    }
                } else if (isSphDom) {
                    const effPpcRes = resolveParticlePpc(node.parameters?.ppc, domainPpc, false);
                    const rawDp = Number(connectedDomain.parameters?.particle_spacing ?? 0);
                    const effDpMm = (rawDp > 0 ? rawDp : (0.02 / Math.cbrt(effPpcRes.ppc))) * 1000;
                    table.appendChild(this.createStatRow('Meshless Spatial Hash', '✅ Auto-Fitted Meshless Bounds (0 B Volumetric Grid)', '#4ade80'));
                    table.appendChild(this.createStatRow('Particle Sampling Spacing', `~${effDpMm.toFixed(2)} mm`, '#4ec9b0'));
                } else {
                    table.appendChild(this.createStatRow('Background Grid', '⚠️ MPM Domain has no background grid connected!', '#f87171'));
                    table.appendChild(this.createStatRow('Model Readiness', '❌ INCOMPLETE: Background grid must be defined and connected', '#f87171'));
                }
            } else {
                table.appendChild(this.createStatRow('Connection Status', '⚠️ Not assigned to any MPM / γ-SPH Domain (Select from dropdown)', '#eab308'));
            }
        } else if (isFemDomain) {
            const connectedMeshes = state ? state.connections
                .filter(c => c.toNode === node.id && (c.toPort === 'mesh' || c.toPort === 'objects' || c.toPort === 'parts' || c.toPort === 'elements' || c.toPort === 'in'))
                .map(c => state.nodes.find(n => n.id === c.fromNode))
                .filter((n): n is Node => !!n) : [];

            const connectedMatConn = state ? state.connections.find(c => c.toNode === node.id && c.toPort === 'material') : null;
            const connectedMat = connectedMatConn && state ? state.nodes.find(n => n.id === connectedMatConn.fromNode) : null;

            if (connectedMeshes.length > 0) {
                const meshLabels = connectedMeshes.map(m => `${(m as any).name || m.parameters?.name || m.type} [${m.id.substring(0, 8)}]`).join(', ');
                table.appendChild(this.createStatRow('Structural Meshes / Parts', meshLabels, '#4ade80'));
                const femCounts = resolveFEMCounts(node, state ?? undefined);
                table.appendChild(this.createStatRow('Discretized Elements', `${femCounts.totalElements.toLocaleString()} elements`, '#38bdf8'));
                table.appendChild(this.createStatRow('Discretized Nodes', `~${femCounts.totalNodes.toLocaleString()} nodes`, '#4ade80'));
            } else {
                table.appendChild(this.createStatRow('Connection Status', '⚠️ No Structural Mesh Connected (Connect LSDynaImporter3D or FEMObject3D)', '#eab308'));
            }

            if (connectedMat) {
                table.appendChild(this.createStatRow('Default Material Binding', `${(connectedMat as any).name || connectedMat.parameters?.name || connectedMat.type} [${connectedMat.id.substring(0, 8)}]`, '#38bdf8'));
            } else {
                table.appendChild(this.createStatRow('Default Material Binding', 'None (Mesh deck or object material active)', '#94a3b8'));
            }

            // Coupled FSI Coupler row for FEM Domain
            const modelCouplers = candidateNodes.filter((n: Node) => n.type === 'FEMFSICoupler3D');
            const otherCouplers = allProjectNodes.filter((n: Node) => n.type === 'FEMFSICoupler3D' && !modelCouplers.some(m => m.id === n.id));

            let currentCouplerId = '';
            if (state) {
                const cConn = state.connections.find((c: any) =>
                    (c.fromNode === node.id && (c.toPort === 'fem' || c.toPort === 'fem_domain' || c.toPort === 'fem_solver')) ||
                    (c.toNode === node.id && c.fromPort === 'fem')
                );
                if (cConn) currentCouplerId = cConn.fromNode === node.id ? cConn.toNode : cConn.fromNode;
            }

            const couplerSelect = document.createElement('select');
            couplerSelect.className = 'property-select';
            couplerSelect.id = `conn-select-${node.id}-coupler`;

            const defCouplerOption = document.createElement('option');
            defCouplerOption.value = '';
            defCouplerOption.textContent = '(None / Standalone Mode)';
            couplerSelect.appendChild(defCouplerOption);

            modelCouplers.forEach((cNode: Node) => {
                const opt = document.createElement('option');
                opt.value = cNode.id;
                opt.textContent = `${(cNode as any).name || cNode.parameters?.name || cNode.type} [${cNode.id.substring(0, 8)}]`;
                if (cNode.id === currentCouplerId) opt.selected = true;
                couplerSelect.appendChild(opt);
            });

            otherCouplers.forEach((cNode: Node) => {
                const opt = document.createElement('option');
                opt.value = cNode.id;
                opt.textContent = `[Project] ${(cNode as any).name || cNode.parameters?.name || cNode.type} [${cNode.id.substring(0, 8)}]`;
                if (cNode.id === currentCouplerId) opt.selected = true;
                couplerSelect.appendChild(opt);
            });

            couplerSelect.addEventListener('change', () => {
                this.syncFemDomainCouplerConnection(node.id, couplerSelect.value);
                this.render(true);
            });

            table.appendChild(this.createTableRow('Coupled FSI Coupler', couplerSelect));

            const connectedCoupler = allProjectNodes.find(n => n.id === currentCouplerId);
            if (connectedCoupler) {
                table.appendChild(this.createStatRow('Bound FSI Coupler', `${(connectedCoupler as any).name || connectedCoupler.parameters?.name || connectedCoupler.type} [${connectedCoupler.id.substring(0, 8)}]`, '#4ade80'));
                table.appendChild(this.createStatRow('Coupling Mode', 'Two-Way Coupled Fluid-Structure Interaction Active', '#4ade80'));
            } else {
                table.appendChild(this.createStatRow('Coupling Mode', 'Standalone Structural Simulation', '#94a3b8'));
            }
        } else if (isFemObject) {
            let currentDomainId = '';
            if (state) {
                const conn = state.connections.find((c: any) =>
                    (c.fromNode === node.id && (c.toPort === 'mesh' || c.toPort === 'objects' || c.toPort === 'parts' || c.toPort === 'elements' || c.toPort === 'fem_objects' || c.toPort === 'in')) ||
                    (c.toNode === node.id && (c.toPort === 'mesh' || c.toPort === 'objects' || c.toPort === 'parts' || c.toPort === 'elements'))
                );
                if (conn) {
                    currentDomainId = conn.fromNode === node.id ? conn.toNode : conn.fromNode;
                }
            }

            const modelDomainNodes = candidateNodes.filter((n: Node) => n.type === 'FEMDomain3D');
            const otherDomainNodes = allProjectNodes.filter((n: Node) => n.type === 'FEMDomain3D' && !modelDomainNodes.some(m => m.id === n.id));

            const select = document.createElement('select');
            select.className = 'property-select';
            select.id = `conn-select-${node.id}-femdomain`;

            const defOption = document.createElement('option');
            defOption.value = '';
            defOption.textContent = '(None / Disconnected)';
            select.appendChild(defOption);

            modelDomainNodes.forEach((domain: Node) => {
                const opt = document.createElement('option');
                opt.value = domain.id;
                opt.textContent = `${(domain as any).name || domain.parameters?.name || domain.type} [${domain.id.substring(0, 8)}]`;
                if (domain.id === currentDomainId) opt.selected = true;
                select.appendChild(opt);
            });

            otherDomainNodes.forEach((domain: Node) => {
                const opt = document.createElement('option');
                opt.value = domain.id;
                opt.textContent = `[Project] ${(domain as any).name || domain.parameters?.name || domain.type} [${domain.id.substring(0, 8)}]`;
                if (domain.id === currentDomainId) opt.selected = true;
                select.appendChild(opt);
            });

            select.addEventListener('change', () => {
                this.syncFemObjectDomainConnection(node.id, select.value);
                this.render(true);
            });

            table.appendChild(this.createTableRow('Target FEM Domain', select));

            const connectedDomain = allProjectNodes.find(n => n.id === currentDomainId);
            if (connectedDomain) {
                table.appendChild(this.createStatRow('Assigned FEM Domain', `${(connectedDomain as any).name || connectedDomain.parameters?.name || connectedDomain.type} [${connectedDomain.id.substring(0, 8)}]`, '#4ade80'));
            } else {
                table.appendChild(this.createStatRow('Connection Status', '⚠️ Not assigned to any FEM Domain (Select from dropdown)', '#eab308'));
            }
        } else if (isFemFsiCoupler) {
            // 1. Eulerian FV CFD Solver Connection
            let currentCfdId = '';
            let currentFemId = '';
            if (state) {
                const cfdConn = state.connections.find((c: any) =>
                    c.toNode === node.id && (c.toPort === 'cfd' || c.toPort === 'cfd_solver')
                );
                if (cfdConn) currentCfdId = cfdConn.fromNode;

                const femConn = state.connections.find((c: any) =>
                    c.toNode === node.id && (c.toPort === 'fem' || c.toPort === 'fem_domain' || c.toPort === 'fem_solver')
                );
                if (femConn) currentFemId = femConn.fromNode;
            }

            // CFD Solver Dropdown
            const modelCfdNodes = candidateNodes.filter((n: Node) => n.type === 'CFDSolver3D');
            const otherCfdNodes = allProjectNodes.filter((n: Node) => n.type === 'CFDSolver3D' && !modelCfdNodes.some(m => m.id === n.id));

            const cfdSelect = document.createElement('select');
            cfdSelect.className = 'property-select';
            cfdSelect.id = `conn-select-${node.id}-cfd`;

            const defCfdOption = document.createElement('option');
            defCfdOption.value = '';
            defCfdOption.textContent = '(None / Disconnected)';
            cfdSelect.appendChild(defCfdOption);

            modelCfdNodes.forEach((solver: Node) => {
                const opt = document.createElement('option');
                opt.value = solver.id;
                const p = solver.parameters || {};
                opt.textContent = `${(solver as any).name || solver.parameters?.name || solver.type} [${solver.id.substring(0, 8)}] (${p.device || 'cuda'}, ${p.precision || 'single'}, CFL=${p.cfl ?? 0.6})`;
                if (solver.id === currentCfdId) opt.selected = true;
                cfdSelect.appendChild(opt);
            });

            otherCfdNodes.forEach((solver: Node) => {
                const opt = document.createElement('option');
                opt.value = solver.id;
                opt.textContent = `[Project] ${(solver as any).name || solver.parameters?.name || solver.type} [${solver.id.substring(0, 8)}]`;
                if (solver.id === currentCfdId) opt.selected = true;
                cfdSelect.appendChild(opt);
            });

            cfdSelect.addEventListener('change', () => {
                this.syncFemFsiCouplerCfdConnection(node.id, cfdSelect.value);
                this.render(true);
            });

            table.appendChild(this.createTableRow('Eulerian FV CFD Solver (cfd)', cfdSelect));

            const connectedCfd = allProjectNodes.find(n => n.id === currentCfdId);
            if (connectedCfd) {
                table.appendChild(this.createStatRow('Bound CFD Solver', `${(connectedCfd as any).name || connectedCfd.parameters?.name || connectedCfd.type} [${connectedCfd.id.substring(0, 8)}]`, '#38bdf8'));
                const p = connectedCfd.parameters || {};
                table.appendChild(this.createStatRow('CFD Hardware & Scheme', `Device: ${p.device || 'cuda'} · Precision: ${p.precision || 'single'} · Scheme: ${p.space_time_scheme || 'ADER-2'}`, '#38bdf8'));
                
                // Trace background mesh of this CFD solver
                const meshConn = state?.connections.find(c => (c.toNode === connectedCfd.id && c.toPort === 'mesh') || (c.fromNode === connectedCfd.id && c.fromPort === 'mesh'));
                const meshNode = meshConn ? allProjectNodes.find(n => n.id === (meshConn.toNode === connectedCfd.id ? meshConn.fromNode : meshConn.toNode)) : null;
                if (meshNode) {
                    const mCounts = resolveMeshCounts(meshNode, state ?? undefined);
                    table.appendChild(this.createStatRow('Eulerian Background Grid', `${(meshNode as any).name || meshNode.parameters?.name || meshNode.type} [${meshNode.id.substring(0, 8)}] (${mCounts.nx} × ${mCounts.ny} × ${mCounts.nz} cells, Total: ${mCounts.totalCells.toLocaleString()})`, '#4ade80'));
                    table.appendChild(this.createStatRow('Grid Cell Spacing (dx)', `dx = dy = dz = ${((mCounts.cellSize ?? 0.01) * 1000).toFixed(2)} mm`, '#4ec9b0'));
                } else {
                    table.appendChild(this.createStatRow('Eulerian Background Grid', '⚠️ CFD Solver has no background grid connected!', '#f87171'));
                }
                table.appendChild(this.createStatRow('Port Wiring', `Wired: [${connectedCfd.id.substring(0, 8)}:telemetry] ➔ [${node.id.substring(0, 8)}:cfd]`, '#4ade80'));
            } else {
                table.appendChild(this.createStatRow('CFD Connection Status', '⚠️ No CFD Solver 3D Connected (Select from dropdown)', '#f87171'));
                table.appendChild(this.createStatRow('Coupling Readiness', '❌ INCOMPLETE: CFD Solver 3D must be connected to port \'cfd\'', '#f87171'));
            }

            // FEM Domain Dropdown
            const modelFemNodes = candidateNodes.filter((n: Node) => n.type === 'FEMDomain3D');
            const otherFemNodes = allProjectNodes.filter((n: Node) => n.type === 'FEMDomain3D' && !modelFemNodes.some(m => m.id === n.id));

            const femSelect = document.createElement('select');
            femSelect.className = 'property-select';
            femSelect.id = `conn-select-${node.id}-fem`;

            const defFemOption = document.createElement('option');
            defFemOption.value = '';
            defFemOption.textContent = '(None / Disconnected)';
            femSelect.appendChild(defFemOption);

            modelFemNodes.forEach((domain: Node) => {
                const opt = document.createElement('option');
                opt.value = domain.id;
                const femCounts = resolveFEMCounts(domain, state ?? undefined);
                opt.textContent = `${(domain as any).name || domain.parameters?.name || domain.type} [${domain.id.substring(0, 8)}] (${femCounts.totalElements.toLocaleString()} elems)`;
                if (domain.id === currentFemId) opt.selected = true;
                femSelect.appendChild(opt);
            });

            otherFemNodes.forEach((domain: Node) => {
                const opt = document.createElement('option');
                opt.value = domain.id;
                opt.textContent = `[Project] ${(domain as any).name || domain.parameters?.name || domain.type} [${domain.id.substring(0, 8)}]`;
                if (domain.id === currentFemId) opt.selected = true;
                femSelect.appendChild(opt);
            });

            femSelect.addEventListener('change', () => {
                this.syncFemFsiCouplerFemConnection(node.id, femSelect.value);
                this.render(true);
            });

            table.appendChild(this.createTableRow('Lagrangian Solid FEM Domain (fem)', femSelect));

            const connectedFem = allProjectNodes.find(n => n.id === currentFemId);
            if (connectedFem) {
                table.appendChild(this.createStatRow('Bound FEM Domain', `${(connectedFem as any).name || connectedFem.parameters?.name || connectedFem.type} [${connectedFem.id.substring(0, 8)}]`, '#4ade80'));
                const fCounts = resolveFEMCounts(connectedFem, state ?? undefined);
                table.appendChild(this.createStatRow('Structural Discretization', `${fCounts.totalElements.toLocaleString()} Hex8 solid elements · ~${fCounts.totalNodes.toLocaleString()} nodes`, '#4ade80'));
                table.appendChild(this.createStatRow('FEM Time Integration', `${connectedFem.parameters?.integration_scheme || 'OnePointKF'} · Flanagan-Belytschko`, '#cbd5e1'));
                table.appendChild(this.createStatRow('Port Wiring', `Wired: [${connectedFem.id.substring(0, 8)}:fem_out] ➔ [${node.id.substring(0, 8)}:fem]`, '#4ade80'));
            } else {
                table.appendChild(this.createStatRow('FEM Connection Status', '⚠️ No FEM Domain 3D Connected (Select from dropdown)', '#f87171'));
                table.appendChild(this.createStatRow('Coupling Readiness', '❌ INCOMPLETE: FEM Domain 3D must be connected to port \'fem\'', '#f87171'));
            }

            if (connectedCfd && connectedFem) {
                table.appendChild(this.createStatRow('Coupling Status', '✅ Two-Way FSI Bridge Fully Wired (Eulerian CFD ⇄ Lagrangian FEM)', '#4ade80'));
                table.appendChild(this.createStatRow('FSI Aperture Method', 'Conservative Separating Axis Theorem (SAT) Cut-Cell Rasterization', '#38bdf8'));
            }
        } else if (isMpmFsiCoupler) {
            const is3D = node.type === 'FSICoupler3D';
            const cfdType = is3D ? 'CFDSolver3D' : 'CFDSolver2D';
            const mpmType = is3D ? 'MPMDomain3D' : 'MPMDomain2D';

            let currentCfdId = '';
            let currentMpmId = '';
            if (state) {
                const cfdConn = state.connections.find((c: any) =>
                    c.toNode === node.id && (c.toPort === 'cfd' || c.toPort === 'cfd_solver')
                );
                if (cfdConn) currentCfdId = cfdConn.fromNode;

                const mpmConn = state.connections.find((c: any) =>
                    c.toNode === node.id && (c.toPort === 'mpm' || c.toPort === 'mpm_domain')
                );
                if (mpmConn) currentMpmId = mpmConn.fromNode;
            }

            // CFD Solver Dropdown
            const modelCfdNodes = candidateNodes.filter((n: Node) => n.type === cfdType);
            const otherCfdNodes = allProjectNodes.filter((n: Node) => n.type === cfdType && !modelCfdNodes.some(m => m.id === n.id));

            const cfdSelect = document.createElement('select');
            cfdSelect.className = 'property-select';
            cfdSelect.id = `conn-select-${node.id}-cfd`;

            const defCfdOption = document.createElement('option');
            defCfdOption.value = '';
            defCfdOption.textContent = '(None / Disconnected)';
            cfdSelect.appendChild(defCfdOption);

            modelCfdNodes.forEach((solver: Node) => {
                const opt = document.createElement('option');
                opt.value = solver.id;
                opt.textContent = `${(solver as any).name || solver.parameters?.name || solver.type} [${solver.id.substring(0, 8)}]`;
                if (solver.id === currentCfdId) opt.selected = true;
                cfdSelect.appendChild(opt);
            });

            otherCfdNodes.forEach((solver: Node) => {
                const opt = document.createElement('option');
                opt.value = solver.id;
                opt.textContent = `[Project] ${(solver as any).name || solver.parameters?.name || solver.type} [${solver.id.substring(0, 8)}]`;
                if (solver.id === currentCfdId) opt.selected = true;
                cfdSelect.appendChild(opt);
            });

            cfdSelect.addEventListener('change', () => {
                this.syncFsiCouplerCfdConnection(node.id, cfdSelect.value);
                this.render(true);
            });

            table.appendChild(this.createTableRow(`Eulerian FV CFD Solver (${cfdType})`, cfdSelect));

            // MPM Domain Dropdown
            const modelMpmNodes = candidateNodes.filter((n: Node) => n.type === mpmType);
            const otherMpmNodes = allProjectNodes.filter((n: Node) => n.type === mpmType && !modelMpmNodes.some(m => m.id === n.id));

            const mpmSelect = document.createElement('select');
            mpmSelect.className = 'property-select';
            mpmSelect.id = `conn-select-${node.id}-mpm`;

            const defMpmOption = document.createElement('option');
            defMpmOption.value = '';
            defMpmOption.textContent = '(None / Disconnected)';
            mpmSelect.appendChild(defMpmOption);

            modelMpmNodes.forEach((domain: Node) => {
                const opt = document.createElement('option');
                opt.value = domain.id;
                opt.textContent = `${(domain as any).name || domain.parameters?.name || domain.type} [${domain.id.substring(0, 8)}]`;
                if (domain.id === currentMpmId) opt.selected = true;
                mpmSelect.appendChild(opt);
            });

            otherMpmNodes.forEach((domain: Node) => {
                const opt = document.createElement('option');
                opt.value = domain.id;
                opt.textContent = `[Project] ${(domain as any).name || domain.parameters?.name || domain.type} [${domain.id.substring(0, 8)}]`;
                if (domain.id === currentMpmId) opt.selected = true;
                mpmSelect.appendChild(opt);
            });

            mpmSelect.addEventListener('change', () => {
                this.syncFsiCouplerMpmConnection(node.id, mpmSelect.value);
                this.render(true);
            });

            table.appendChild(this.createTableRow(`Lagrangian Solid MPM Domain (${mpmType})`, mpmSelect));

            const connectedCfd = allProjectNodes.find(n => n.id === currentCfdId);
            const connectedMpm = allProjectNodes.find(n => n.id === currentMpmId);
            if (connectedCfd && connectedMpm) {
                table.appendChild(this.createStatRow('Coupling Status', '✅ Two-Way FSI Bridge Fully Wired (Eulerian CFD ⇄ Lagrangian MPM)', '#4ade80'));
            } else {
                table.appendChild(this.createStatRow('Coupling Status', '⚠️ Incomplete Solver Domain Connection(s)', '#f87171'));
            }
        } else if (isCharge) {
            // Charge node: Target Domain and Material
            let currentDomainId = '';
            if (state) {
                const conn = state.connections.find((c: any) =>
                    (c.fromNode === node.id && (c.toPort === 'charge' || c.toPort === 'explosive')) ||
                    (c.toNode === node.id && (c.fromPort === 'charge' || c.fromPort === 'explosive'))
                );
                if (conn) {
                    currentDomainId = conn.fromNode === node.id ? conn.toNode : conn.fromNode;
                }
            }
            if (!currentDomainId && node.parameters['target_domain']) {
                currentDomainId = node.parameters['target_domain'];
            }

            const targetSolverType = node.type === 'Charge3D' ? 'CFDSolver3D' : (node.type === 'Charge2D' ? 'CFDSolver2D' : 'CFDSolver');
            const solverNodes = candidateNodes.filter((n: Node) => n.type === targetSolverType || ['CFDSolver', 'CFDSolver2D', 'CFDSolver3D'].includes(n.type));

            const domainSelect = document.createElement('select');
            domainSelect.className = 'property-select';
            domainSelect.id = `conn-select-${node.id}-target-domain`;

            const defDomOption = document.createElement('option');
            defDomOption.value = '';
            defDomOption.textContent = '(None / Disconnected)';
            domainSelect.appendChild(defDomOption);

            solverNodes.forEach((solver: Node) => {
                const opt = document.createElement('option');
                opt.value = solver.id;
                opt.textContent = `${(solver as any).name || solver.parameters?.name || solver.type} [${solver.id.substring(0, 8)}]`;
                if (solver.id === currentDomainId) opt.selected = true;
                domainSelect.appendChild(opt);
            });

            domainSelect.addEventListener('change', () => {
                this.syncChargeTargetDomain(node.id, domainSelect.value);
                this.render(true);
            });

            table.appendChild(this.createTableRow('Target CFD Domain', domainSelect));

            const connectedDomain = allProjectNodes.find(n => n.id === currentDomainId);
            if (connectedDomain) {
                table.appendChild(this.createStatRow('Assigned CFD Domain', `${(connectedDomain as any).name || connectedDomain.parameters?.name || connectedDomain.type} [${connectedDomain.id.substring(0, 8)}]`, '#38bdf8'));
                table.appendChild(this.createStatRow('Connection Port', `Wired: [${node.id.substring(0, 8)}:out] ➔ [${connectedDomain.id.substring(0, 8)}:charge]`, '#4ade80'));
            } else {
                table.appendChild(this.createStatRow('Domain Status', '⚠️ Not connected to any CFD solver domain (Select from dropdown)', '#f87171'));
            }

            // Material selection for Charge
            let currentMatId = '';
            if (state) {
                const conn = state.connections.find((c: any) =>
                    (c.toNode === node.id && (c.toPort === 'material' || c.toPort === 'mat')) ||
                    (c.fromNode === node.id && (c.fromPort === 'material' || c.fromPort === 'mat'))
                );
                if (conn) {
                    currentMatId = conn.toNode === node.id ? conn.fromNode : conn.toNode;
                }
            }
            if (!currentMatId && node.parameters['material']) {
                currentMatId = node.parameters['material'];
            }

            const matNodes = candidateNodes.filter((n: Node) => n.type === 'Material');
            const matSelect = document.createElement('select');
            matSelect.className = 'property-select';
            matSelect.id = `conn-select-${node.id}-material`;

            const defMatOption = document.createElement('option');
            defMatOption.value = '';
            defMatOption.textContent = '(None / Disconnected)';
            matSelect.appendChild(defMatOption);

            matNodes.forEach((mat: Node) => {
                const opt = document.createElement('option');
                opt.value = mat.id;
                const p = mat.parameters || {};
                const preset = p.preset || p.material_model || 'Material';
                opt.textContent = `${(mat as any).name || p.name || mat.type} [${mat.id.substring(0, 8)}] (${preset})`;
                if (mat.id === currentMatId) opt.selected = true;
                matSelect.appendChild(opt);
            });

            matSelect.addEventListener('change', () => {
                this.syncChargeMaterial(node.id, matSelect.value);
                this.render(true);
            });

            table.appendChild(this.createTableRow('Assigned Explosive Material', matSelect));

            const connectedMat = allProjectNodes.find(n => n.id === currentMatId);
            if (connectedMat) {
                const p = connectedMat.parameters || {};
                table.appendChild(this.createStatRow('Constitutive Material', `${(connectedMat as any).name || p.name || connectedMat.type} [${connectedMat.id.substring(0, 8)}] (${p.preset || p.material_model})`, '#ba68c8'));
                if (p.det_vel) table.appendChild(this.createStatRow('Detonation Velocity (D_CJ)', `${Number(p.det_vel).toLocaleString()} m/s`, '#f97316'));
                if (p.detonation_energy) table.appendChild(this.createStatRow('Detonation Energy (E_0)', `${(Number(p.detonation_energy) / 1e6).toFixed(2)} MJ/kg`, '#f97316'));
                table.appendChild(this.createStatRow('Material Port Wiring', `Wired: [${connectedMat.id.substring(0, 8)}:out] ➔ [${node.id.substring(0, 8)}:material]`, '#4ade80'));
            } else {
                table.appendChild(this.createStatRow('Material Status', '⚠️ No Explosive Material Assigned (Select JWL or Reactive Burn material)', '#f87171'));
            }
        } else if (isMaterial) {
            const p = node.parameters || {};
            const isIdealGas = p.material_model === 'Ideal Gas';
            const isTaitWater = p.material_model === 'Tait Water';
            const isEnergetic = ['JWL Programmed Burn', 'JWL Detonation Gas', 'Lee-Tarver Ignition & Growth', 'CREST Reactive Burn', 'Davis Reactive Burn', 'Ideal Gas Charge'].includes(p.material_model);

            if (isIdealGas) {
                // Ambient Air Target CFD Domain
                let currentAirSolverId = '';
                if (state) {
                    const conn = state.connections.find((c: any) =>
                        (c.fromNode === node.id && c.toPort === 'air') ||
                        (c.toNode === node.id && c.fromPort === 'air')
                    );
                    if (conn) {
                        currentAirSolverId = conn.fromNode === node.id ? conn.toNode : conn.fromNode;
                    }
                }
                if (!currentAirSolverId && node.parameters['ambient_air_target']) {
                    currentAirSolverId = node.parameters['ambient_air_target'];
                }

                const cfdSolvers = candidateNodes.filter((n: Node) => ['CFDSolver', 'CFDSolver2D', 'CFDSolver3D', 'MarineHarbourDomain'].includes(n.type));

                const airDomSelect = document.createElement('select');
                airDomSelect.className = 'property-select';
                airDomSelect.id = `conn-select-${node.id}-ambient-air-domain`;

                const defOpt = document.createElement('option');
                defOpt.value = '';
                defOpt.textContent = '(None / Disconnected)';
                airDomSelect.appendChild(defOpt);

                cfdSolvers.forEach((solver: Node) => {
                    const opt = document.createElement('option');
                    opt.value = solver.id;
                    opt.textContent = `${(solver as any).name || solver.parameters?.name || solver.type} [${solver.id.substring(0, 8)}]`;
                    if (solver.id === currentAirSolverId) opt.selected = true;
                    airDomSelect.appendChild(opt);
                });

                if (currentAirSolverId && !cfdSolvers.some(s => s.id === currentAirSolverId)) {
                    const fallbackNode = allProjectNodes.find(n => n.id === currentAirSolverId);
                    const opt = document.createElement('option');
                    opt.value = currentAirSolverId;
                    opt.textContent = fallbackNode ? `${(fallbackNode as any).name || fallbackNode.parameters?.name || fallbackNode.type} [${currentAirSolverId.substring(0, 8)}]` : `Current [${currentAirSolverId}]`;
                    opt.selected = true;
                    airDomSelect.appendChild(opt);
                }

                airDomSelect.addEventListener('change', () => {
                    this.syncAmbientAirTarget(node.id, airDomSelect.value);
                    this.render(true);
                });

                table.appendChild(this.createTableRow('Ambient Air CFD Domain (air)', airDomSelect));

                const connectedSolver = allProjectNodes.find(n => n.id === currentAirSolverId);
                if (connectedSolver) {
                    table.appendChild(this.createStatRow('Target Solver Domain', `${(connectedSolver as any).name || connectedSolver.parameters?.name || connectedSolver.type} [${connectedSolver.id.substring(0, 8)}]`, '#38bdf8'));
                    table.appendChild(this.createStatRow('Role', '💨 Active Ambient Atmospheric Air for Eulerian Fluid Domain', '#4ade80'));
                    table.appendChild(this.createStatRow('Port Wiring', `Wired: [${node.id.substring(0, 8)}:out] ➔ [${connectedSolver.id.substring(0, 8)}:air]`, '#4ade80'));
                } else {
                    table.appendChild(this.createStatRow('Role Status', '⚠️ Unassigned Air (Not connected to any CFD solver)', '#f59e0b'));
                }
            } else if (isTaitWater) {
                // Tait Water Target UNDEX / Marine Harbour Domain
                let currentWaterSolverId = '';
                if (state) {
                    const conn = state.connections.find((c: any) =>
                        (c.fromNode === node.id && (c.toPort === 'water' || c.toPort === 'seawater')) ||
                        (c.toNode === node.id && (c.fromPort === 'water' || c.fromPort === 'seawater'))
                    );
                    if (conn) {
                        currentWaterSolverId = conn.fromNode === node.id ? conn.toNode : conn.fromNode;
                    }
                }
                if (!currentWaterSolverId && node.parameters['water_target']) {
                    currentWaterSolverId = node.parameters['water_target'];
                }

                const undexSolvers = candidateNodes.filter((n: Node) => ['MarineHarbourDomain', 'CFDSolver3D'].includes(n.type));

                const waterDomSelect = document.createElement('select');
                waterDomSelect.className = 'property-select';
                waterDomSelect.id = `conn-select-${node.id}-water-domain`;

                const defOpt = document.createElement('option');
                defOpt.value = '';
                defOpt.textContent = '(None / Disconnected)';
                waterDomSelect.appendChild(defOpt);

                undexSolvers.forEach((solver: Node) => {
                    const opt = document.createElement('option');
                    opt.value = solver.id;
                    opt.textContent = `${(solver as any).name || solver.parameters?.name || solver.type} [${solver.id.substring(0, 8)}]`;
                    if (solver.id === currentWaterSolverId) opt.selected = true;
                    waterDomSelect.appendChild(opt);
                });

                if (currentWaterSolverId && !undexSolvers.some(s => s.id === currentWaterSolverId)) {
                    const fallbackNode = allProjectNodes.find(n => n.id === currentWaterSolverId);
                    const opt = document.createElement('option');
                    opt.value = currentWaterSolverId;
                    opt.textContent = fallbackNode ? `${(fallbackNode as any).name || fallbackNode.parameters?.name || fallbackNode.type} [${currentWaterSolverId.substring(0, 8)}]` : `Current [${currentWaterSolverId}]`;
                    opt.selected = true;
                    waterDomSelect.appendChild(opt);
                }

                waterDomSelect.addEventListener('change', () => {
                    this.syncWaterTargetDomain(node.id, waterDomSelect.value);
                    this.render(true);
                });

                table.appendChild(this.createTableRow('Target UNDEX Domain (water)', waterDomSelect));

                const connectedSolver = allProjectNodes.find(n => n.id === currentWaterSolverId);
                if (connectedSolver) {
                    table.appendChild(this.createStatRow('Target UNDEX Domain', `${(connectedSolver as any).name || connectedSolver.parameters?.name || connectedSolver.type} [${connectedSolver.id.substring(0, 8)}]`, '#38bdf8'));
                    table.appendChild(this.createStatRow('Role', '🌊 Compressible Seawater Tait Water Equation of State', '#4ade80'));
                    table.appendChild(this.createStatRow('Port Wiring', `Wired: [${node.id.substring(0, 8)}:out] ➔ [${connectedSolver.id.substring(0, 8)}:water]`, '#4ade80'));
                } else {
                    table.appendChild(this.createStatRow('Role Status', '⚠️ Unassigned Seawater (Not connected to any UNDEX domain)', '#f59e0b'));
                }
            } else if (isEnergetic) {
                // Energetic material: can connect to Charge nodes
                const chargeNodes = candidateNodes.filter((n: Node) => ['Charge1D', 'Charge2D', 'Charge3D'].includes(n.type));
                let currentChargeId = '';
                if (state) {
                    const conn = state.connections.find((c: any) =>
                        (c.fromNode === node.id || c.toNode === node.id) &&
                        (c.toPort === 'material' || c.fromPort === 'material') &&
                        chargeNodes.some(ch => ch.id === c.toNode || ch.id === c.fromNode)
                    );
                    if (conn) {
                        currentChargeId = conn.toNode === node.id ? conn.fromNode : conn.toNode;
                    }
                }

                const chgSelect = document.createElement('select');
                chgSelect.className = 'property-select';
                chgSelect.id = `conn-select-${node.id}-target-charge`;

                const defOpt = document.createElement('option');
                defOpt.value = '';
                defOpt.textContent = '(None / Disconnected)';
                chgSelect.appendChild(defOpt);

                chargeNodes.forEach((chg: Node) => {
                    const opt = document.createElement('option');
                    opt.value = chg.id;
                    opt.textContent = `${(chg as any).name || chg.parameters?.name || chg.type} [${chg.id.substring(0, 8)}] (${chg.parameters?.charge_mass ?? 0.85} kg)`;
                    if (chg.id === currentChargeId) opt.selected = true;
                    chgSelect.appendChild(opt);
                });

                if (currentChargeId && !chargeNodes.some(c => c.id === currentChargeId)) {
                    const fallbackNode = allProjectNodes.find(n => n.id === currentChargeId);
                    const opt = document.createElement('option');
                    opt.value = currentChargeId;
                    opt.textContent = fallbackNode ? `${(fallbackNode as any).name || fallbackNode.parameters?.name || fallbackNode.type} [${currentChargeId.substring(0, 8)}]` : `Current [${currentChargeId}]`;
                    opt.selected = true;
                    chgSelect.appendChild(opt);
                }

                chgSelect.addEventListener('change', () => {
                    this.syncMaterialToCharge(node.id, chgSelect.value);
                    this.render(true);
                });

                table.appendChild(this.createTableRow('Assigned High-Explosive Charge', chgSelect));

                const connectedChg = allProjectNodes.find(n => n.id === currentChargeId);
                if (connectedChg) {
                    table.appendChild(this.createStatRow('Target Charge Entity', `${(connectedChg as any).name || connectedChg.parameters?.name || connectedChg.type} [${connectedChg.id.substring(0, 8)}]`, '#f97316'));
                    table.appendChild(this.createStatRow('Port Wiring', `Wired: [${node.id.substring(0, 8)}:out] ➔ [${connectedChg.id.substring(0, 8)}:material]`, '#4ade80'));
                } else {
                    table.appendChild(this.createStatRow('Charge Status', 'ℹ️ Unassigned Material (Select charge above to wire)', '#94a3b8'));
                }
            } else {
                // Solid material: show bound solid objects
                const validSolidTargetTypes = ['MPMObject2D', 'MPMObject3D', 'SPHObject3D', 'FEMObject3D', 'LSDynaImporter3D', 'FEMBeam3D', 'FEMRebar3D', 'RigidBody3D', 'MarineHarbourDomain', 'CFDSolver3D'];
                const boundObjects = candidateNodes.filter((n: Node) => {
                    if (!validSolidTargetTypes.includes(n.type)) return false;
                    const matConn = state?.connections.find((c: any) =>
                        (c.fromNode === n.id || c.toNode === n.id) &&
                        (c.toPort === 'material' || c.fromPort === 'material' || c.toPort === 'mat' || c.fromPort === 'mat' || c.toPort === 'seabed' || c.fromPort === 'seabed')
                    );
                    if (matConn) {
                        const connMatId = matConn.toNode === n.id ? matConn.fromNode : matConn.toNode;
                        return connMatId === node.id;
                    }
                    return n.parameters?.material === node.id || (n.parameters?.seabed_foundation === node.id && (n.type === 'MarineHarbourDomain' || n.type === 'CFDSolver3D'));
                });
                if (boundObjects.length > 0) {
                    table.appendChild(this.createStatRow('Assigned Solid / Foundation Objects', `${boundObjects.length} object(s): ${boundObjects.map(o => (o as any).name || o.parameters?.name || o.type).join(', ')}`, '#4ade80'));
                } else {
                    table.appendChild(this.createStatRow('Solid Assignment', 'ℹ️ Not assigned to any structural objects or seabed foundation', '#94a3b8'));
                }
            }
        }

        content.appendChild(table);
        accordion.appendChild(content);
        return accordion;
    }

    private syncMeshConnection(nodeId: string, meshId: string): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        state.connections = state.connections.filter(c => 
            !(c.toNode === nodeId && (c.toPort === 'mesh' || c.toPort === 'in' || c.toPort === 'grid')) &&
            !(c.fromNode === nodeId && (c.fromPort === 'mesh' || c.fromPort === 'grid'))
        );

        if (meshId) {
            const meshNode = state.nodes.find(n => n.id === meshId);
            if (meshNode) {
                state.connections.push({
                    fromNode: meshId,
                    fromPort: 'mesh',
                    toNode: nodeId,
                    toPort: 'mesh'
                });
            }
        }

        const targetModel = this.stateManager.getModelForNode(nodeId) || this.stateManager.getActiveModel();
        if (targetModel) {
            this.stateManager.setModelStatus(targetModel.id, 'UNINITIALIZED');
            this.stateManager.healModelGraph(targetModel);
        }
        this.stateManager.pushState(state);
    }

    private syncMeshTargetConnection(meshId: string, targetId: string): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        state.connections = state.connections.filter(c => 
            !(c.fromNode === meshId && (c.fromPort === 'mesh' || c.toPort === 'mesh')) &&
            !(c.toNode === meshId && (c.toPort === 'mesh' || c.fromPort === 'mesh'))
        );

        if (targetId) {
            const targetNode = state.nodes.find(n => n.id === targetId);
            if (targetNode) {
                state.connections.push({
                    fromNode: meshId,
                    fromPort: 'mesh',
                    toNode: targetId,
                    toPort: 'mesh'
                });
            }
        }

        const targetModel = this.stateManager.getModelForNode(meshId) || this.stateManager.getActiveModel();
        if (targetModel) {
            this.stateManager.setModelStatus(targetModel.id, 'UNINITIALIZED');
            this.stateManager.healModelGraph(targetModel);
        }
        this.stateManager.pushState(state);
    }

    private syncObjectDomainConnection(objId: string, domainId: string): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        state.connections = state.connections.filter(c => 
            !(c.fromNode === objId && (c.toPort === 'objects' || c.toPort === 'mpm_objects' || c.toPort === 'in')) &&
            !(c.toNode === objId && c.toPort === 'objects')
        );

        if (domainId) {
            const domainNode = state.nodes.find(n => n.id === domainId);
            if (domainNode) {
                state.connections.push({
                    fromNode: objId,
                    fromPort: 'out',
                    toNode: domainId,
                    toPort: 'objects'
                });
            }
        }

        const targetModel = this.stateManager.getModelForNode(objId) || this.stateManager.getActiveModel();
        if (targetModel) {
            this.stateManager.setModelStatus(targetModel.id, 'UNINITIALIZED');
            this.stateManager.healModelGraph(targetModel);
        }
        this.stateManager.pushState(state);
    }

    private syncFemObjectDomainConnection(objId: string, domainId: string): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        state.connections = state.connections.filter(c => 
            !(c.fromNode === objId && (c.toPort === 'mesh' || c.toPort === 'objects' || c.toPort === 'parts' || c.toPort === 'elements' || c.toPort === 'in' || c.toPort === 'fem_objects')) &&
            !(c.toNode === objId && (c.toPort === 'mesh' || c.toPort === 'objects' || c.toPort === 'parts' || c.toPort === 'elements'))
        );

        if (domainId) {
            const domainNode = state.nodes.find(n => n.id === domainId);
            if (domainNode) {
                state.connections.push({
                    fromNode: objId,
                    fromPort: 'out',
                    toNode: domainId,
                    toPort: 'mesh'
                });
            }
        }

        const targetModel = this.stateManager.getModelForNode(objId) || this.stateManager.getActiveModel();
        if (targetModel) {
            this.stateManager.setModelStatus(targetModel.id, 'UNINITIALIZED');
            this.stateManager.healModelGraph(targetModel);
        }
        this.stateManager.pushState(state);
    }

    private syncFemFsiCouplerCfdConnection(couplerId: string, cfdId: string): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        state.connections = state.connections.filter(c => 
            !(c.toNode === couplerId && (c.toPort === 'cfd' || c.toPort === 'cfd_solver'))
        );

        if (cfdId) {
            const cfdNode = state.nodes.find(n => n.id === cfdId);
            if (cfdNode) {
                state.connections.push({
                    fromNode: cfdId,
                    fromPort: 'telemetry',
                    toNode: couplerId,
                    toPort: 'cfd'
                });
            }
        }

        const targetModel = this.stateManager.getModelForNode(couplerId) || this.stateManager.getActiveModel();
        if (targetModel) {
            this.stateManager.setModelStatus(targetModel.id, 'UNINITIALIZED');
            this.stateManager.healModelGraph(targetModel);
        }
        this.stateManager.pushState(state);
    }

    private syncFemFsiCouplerFemConnection(couplerId: string, femId: string): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        state.connections = state.connections.filter(c => 
            !(c.toNode === couplerId && (c.toPort === 'fem' || c.toPort === 'fem_domain' || c.toPort === 'fem_solver'))
        );

        if (femId) {
            const femNode = state.nodes.find(n => n.id === femId);
            if (femNode) {
                state.connections.push({
                    fromNode: femId,
                    fromPort: 'fem_out',
                    toNode: couplerId,
                    toPort: 'fem'
                });
            }
        }

        const targetModel = this.stateManager.getModelForNode(couplerId) || this.stateManager.getActiveModel();
        if (targetModel) {
            this.stateManager.setModelStatus(targetModel.id, 'UNINITIALIZED');
            this.stateManager.healModelGraph(targetModel);
        }
        this.stateManager.pushState(state);
    }

    private syncFsiCouplerCfdConnection(couplerId: string, cfdId: string): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        state.connections = state.connections.filter(c => 
            !(c.toNode === couplerId && (c.toPort === 'cfd' || c.toPort === 'cfd_solver'))
        );

        if (cfdId) {
            const cfdNode = state.nodes.find(n => n.id === cfdId);
            if (cfdNode) {
                state.connections.push({
                    fromNode: cfdId,
                    fromPort: 'telemetry',
                    toNode: couplerId,
                    toPort: 'cfd'
                });
            }
        }

        const targetModel = this.stateManager.getModelForNode(couplerId) || this.stateManager.getActiveModel();
        if (targetModel) {
            this.stateManager.setModelStatus(targetModel.id, 'UNINITIALIZED');
            this.stateManager.healModelGraph(targetModel);
        }
        this.stateManager.pushState(state);
    }

    private syncFsiCouplerMpmConnection(couplerId: string, mpmId: string): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        state.connections = state.connections.filter(c => 
            !(c.toNode === couplerId && (c.toPort === 'mpm' || c.toPort === 'mpm_domain'))
        );

        if (mpmId) {
            const mpmNode = state.nodes.find(n => n.id === mpmId);
            if (mpmNode) {
                state.connections.push({
                    fromNode: mpmId,
                    fromPort: 'mpm_out',
                    toNode: couplerId,
                    toPort: 'mpm'
                });
            }
        }

        const targetModel = this.stateManager.getModelForNode(couplerId) || this.stateManager.getActiveModel();
        if (targetModel) {
            this.stateManager.setModelStatus(targetModel.id, 'UNINITIALIZED');
            this.stateManager.healModelGraph(targetModel);
        }
        this.stateManager.pushState(state);
    }

    private syncSolverCouplerConnection(solverId: string, couplerId: string, solverOutPort: string, couplerPort: string): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        state.connections = state.connections.filter(c => 
            !(c.fromNode === solverId && (c.toPort === couplerPort || c.toPort === 'cfd_solver' || c.toPort === 'fem_domain' || c.toPort === 'mpm_domain'))
        );

        if (couplerId) {
            state.connections = state.connections.filter(c => 
                !(c.toNode === couplerId && (c.toPort === couplerPort || c.toPort === 'cfd_solver' || c.toPort === 'fem_domain' || c.toPort === 'mpm_domain'))
            );
            state.connections.push({
                fromNode: solverId,
                fromPort: solverOutPort,
                toNode: couplerId,
                toPort: couplerPort
            });
        }

        const targetModel = this.stateManager.getModelForNode(solverId) || this.stateManager.getActiveModel();
        if (targetModel) {
            this.stateManager.setModelStatus(targetModel.id, 'UNINITIALIZED');
            this.stateManager.healModelGraph(targetModel);
        }
        this.stateManager.pushState(state);
    }

    private syncFemDomainCouplerConnection(domainId: string, couplerId: string): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        state.connections = state.connections.filter(c => 
            !(c.fromNode === domainId && (c.toPort === 'fem' || c.toPort === 'fem_domain' || c.toPort === 'fem_solver'))
        );

        if (couplerId) {
            state.connections = state.connections.filter(c => 
                !(c.toNode === couplerId && (c.toPort === 'fem' || c.toPort === 'fem_domain' || c.toPort === 'fem_solver'))
            );
            state.connections.push({
                fromNode: domainId,
                fromPort: 'fem_out',
                toNode: couplerId,
                toPort: 'fem'
            });
        }

        const targetModel = this.stateManager.getModelForNode(domainId) || this.stateManager.getActiveModel();
        if (targetModel) {
            this.stateManager.setModelStatus(targetModel.id, 'UNINITIALIZED');
            this.stateManager.healModelGraph(targetModel);
        }
        this.stateManager.pushState(state);
    }

    private syncAirConnection(solverId: string, airId: string): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        state.connections = state.connections.filter(c => 
            !(c.toNode === solverId && c.toPort === 'air') &&
            !(c.fromNode === solverId && c.fromPort === 'air')
        );

        if (airId) {
            state.connections.push({
                fromNode: airId,
                fromPort: 'out',
                toNode: solverId,
                toPort: 'air'
            });
        }

        const solverNode = state.nodes.find(n => n.id === solverId);
        if (solverNode) {
            solverNode.parameters['ambient_air_material'] = airId;
        }
        if (airId) {
            const airNode = state.nodes.find(n => n.id === airId);
            if (airNode && airNode.parameters['material_model'] === 'Ideal Gas') {
                airNode.parameters['ambient_air_target'] = solverId;
            }
        }

        const targetModel = this.stateManager.getModelForNode(solverId) || this.stateManager.getActiveModel();
        if (targetModel) {
            this.stateManager.setModelStatus(targetModel.id, 'UNINITIALIZED');
            this.stateManager.healModelGraph(targetModel);
        }
        this.stateManager.pushState(state);
    }

    private syncExplosiveChargeConnection(solverId: string, chargeId: string): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        state.connections = state.connections.filter(c => 
            !(c.toNode === solverId && (c.toPort === 'charge' || c.toPort === 'explosive')) &&
            !(c.fromNode === solverId && (c.fromPort === 'charge' || c.fromPort === 'explosive'))
        );

        if (chargeId) {
            state.connections.push({
                fromNode: chargeId,
                fromPort: 'out',
                toNode: solverId,
                toPort: 'charge'
            });
            const chgNode = state.nodes.find(n => n.id === chargeId);
            if (chgNode) {
                chgNode.parameters['target_domain'] = solverId;
            }
        }

        const solverNode = state.nodes.find(n => n.id === solverId);
        if (solverNode) {
            solverNode.parameters['explosive_charge'] = chargeId;
        }

        const targetModel = this.stateManager.getModelForNode(solverId) || this.stateManager.getActiveModel();
        if (targetModel) {
            this.stateManager.setModelStatus(targetModel.id, 'UNINITIALIZED');
            this.stateManager.healModelGraph(targetModel);
        }
        this.stateManager.pushState(state);
    }

    private syncChargeTargetDomain(chargeId: string, domainId: string): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        state.connections = state.connections.filter(c => 
            !(c.fromNode === chargeId && (c.toPort === 'charge' || c.toPort === 'explosive'))
        );

        if (domainId) {
            state.connections.push({
                fromNode: chargeId,
                fromPort: 'out',
                toNode: domainId,
                toPort: 'charge'
            });
            const domNode = state.nodes.find(n => n.id === domainId);
            if (domNode) {
                domNode.parameters['explosive_charge'] = chargeId;
            }
        }

        const chgNode = state.nodes.find(n => n.id === chargeId);
        if (chgNode) {
            chgNode.parameters['target_domain'] = domainId;
        }

        const targetModel = this.stateManager.getModelForNode(chargeId) || this.stateManager.getActiveModel();
        if (targetModel) {
            this.stateManager.setModelStatus(targetModel.id, 'UNINITIALIZED');
            this.stateManager.healModelGraph(targetModel);
        }
        this.stateManager.pushState(state);
    }

    private syncChargeMaterial(chargeId: string, matId: string): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        state.connections = state.connections.filter(c => 
            !((c.toNode === chargeId || c.fromNode === chargeId) && (c.toPort === 'material' || c.fromPort === 'material'))
        );

        if (matId) {
            state.connections.push({
                fromNode: matId,
                fromPort: 'material',
                toNode: chargeId,
                toPort: 'material'
            });
        }

        const chgNode = state.nodes.find(n => n.id === chargeId);
        if (chgNode) {
            chgNode.parameters['material'] = matId;
        }

        const targetModel = this.stateManager.getModelForNode(chargeId) || this.stateManager.getActiveModel();
        if (targetModel) {
            this.stateManager.setModelStatus(targetModel.id, 'UNINITIALIZED');
            this.stateManager.healModelGraph(targetModel);
        }
        this.stateManager.pushState(state);
    }

    private syncAmbientAirTarget(matId: string, solverId: string): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        state.connections = state.connections.filter(c => 
            !(c.fromNode === matId && c.toPort === 'air') &&
            !(c.toNode === matId && c.fromPort === 'air')
        );

        if (solverId) {
            // Also clear any other air connection on target solver
            state.connections = state.connections.filter(c => !(c.toNode === solverId && c.toPort === 'air'));
            state.connections.push({
                fromNode: matId,
                fromPort: 'out',
                toNode: solverId,
                toPort: 'air'
            });
            const solverNode = state.nodes.find(n => n.id === solverId);
            if (solverNode) {
                solverNode.parameters['ambient_air_material'] = matId;
            }
        }

        const matNode = state.nodes.find(n => n.id === matId);
        if (matNode) {
            matNode.parameters['ambient_air_target'] = solverId;
        }

        const targetModel = this.stateManager.getModelForNode(matId) || this.stateManager.getActiveModel();
        if (targetModel) {
            this.stateManager.setModelStatus(targetModel.id, 'UNINITIALIZED');
            this.stateManager.healModelGraph(targetModel);
        }
        this.stateManager.pushState(state);
    }

    private syncMaterialToCharge(matId: string, chargeId: string): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        state.connections = state.connections.filter(c => 
            !((c.fromNode === matId || c.toNode === matId) && (c.toPort === 'material' || c.fromPort === 'material') && (c.toNode === chargeId || c.fromNode === chargeId))
        );

        if (chargeId) {
            state.connections.push({
                fromNode: matId,
                fromPort: 'material',
                toNode: chargeId,
                toPort: 'material'
            });
            const chgNode = state.nodes.find(n => n.id === chargeId);
            if (chgNode) {
                chgNode.parameters['material'] = matId;
            }
        }

        const targetModel = this.stateManager.getModelForNode(matId) || this.stateManager.getActiveModel();
        if (targetModel) {
            this.stateManager.setModelStatus(targetModel.id, 'UNINITIALIZED');
            this.stateManager.healModelGraph(targetModel);
        }
        this.stateManager.pushState(state);
    }

    private syncWaterConnection(solverId: string, waterId: string): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        state.connections = state.connections.filter(c => 
            !(c.toNode === solverId && (c.toPort === 'water' || c.toPort === 'seawater')) &&
            !(c.fromNode === solverId && (c.fromPort === 'water' || c.fromPort === 'seawater'))
        );

        if (waterId) {
            state.connections.push({
                fromNode: waterId,
                fromPort: 'out',
                toNode: solverId,
                toPort: 'water'
            });
        }

        const solverNode = state.nodes.find(n => n.id === solverId);
        if (solverNode) {
            solverNode.parameters['seawater_material'] = waterId;
            solverNode.parameters['water_material'] = waterId;
        }

        const targetModel = this.stateManager.getModelForNode(solverId) || this.stateManager.getActiveModel();
        if (targetModel) {
            this.stateManager.setModelStatus(targetModel.id, 'UNINITIALIZED');
            this.stateManager.healModelGraph(targetModel);
        }
        this.stateManager.pushState(state);
    }

    private syncSeabedConnection(solverId: string, seabedId: string): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        state.connections = state.connections.filter(c => 
            !(c.toNode === solverId && c.toPort === 'seabed') &&
            !(c.fromNode === solverId && c.fromPort === 'seabed')
        );

        if (seabedId) {
            state.connections.push({
                fromNode: seabedId,
                fromPort: 'out',
                toNode: solverId,
                toPort: 'seabed'
            });
        }

        const solverNode = state.nodes.find(n => n.id === solverId);
        if (solverNode) {
            solverNode.parameters['seabed_foundation'] = seabedId;
        }

        const targetModel = this.stateManager.getModelForNode(solverId) || this.stateManager.getActiveModel();
        if (targetModel) {
            this.stateManager.setModelStatus(targetModel.id, 'UNINITIALIZED');
            this.stateManager.healModelGraph(targetModel);
        }
        this.stateManager.pushState(state);
    }

    private syncDetonatorConnection(solverId: string, detId: string): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        state.connections = state.connections.filter(c => 
            !(c.toNode === solverId && (c.toPort === 'detonator' || c.toPort === 'trigger')) &&
            !(c.fromNode === solverId && (c.fromPort === 'detonator' || c.fromPort === 'trigger'))
        );

        if (detId) {
            state.connections.push({
                fromNode: detId,
                fromPort: 'detonator',
                toNode: solverId,
                toPort: 'detonator'
            });
        }

        const solverNode = state.nodes.find(n => n.id === solverId);
        if (solverNode) {
            solverNode.parameters['connected_detonators'] = detId;
        }

        const targetModel = this.stateManager.getModelForNode(solverId) || this.stateManager.getActiveModel();
        if (targetModel) {
            this.stateManager.setModelStatus(targetModel.id, 'UNINITIALIZED');
            this.stateManager.healModelGraph(targetModel);
        }
        this.stateManager.pushState(state);
    }

    private syncWaterTargetDomain(matId: string, solverId: string): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        state.connections = state.connections.filter(c => 
            !(c.fromNode === matId && (c.toPort === 'water' || c.toPort === 'seawater')) &&
            !(c.toNode === matId && (c.fromPort === 'water' || c.fromPort === 'seawater'))
        );

        if (solverId) {
            state.connections = state.connections.filter(c => !(c.toNode === solverId && (c.toPort === 'water' || c.toPort === 'seawater')));
            state.connections.push({
                fromNode: matId,
                fromPort: 'out',
                toNode: solverId,
                toPort: 'water'
            });
            const solverNode = state.nodes.find(n => n.id === solverId);
            if (solverNode) {
                solverNode.parameters['seawater_material'] = matId;
                solverNode.parameters['water_material'] = matId;
            }
        }

        const matNode = state.nodes.find(n => n.id === matId);
        if (matNode) {
            matNode.parameters['water_target'] = solverId;
        }

        const targetModel = this.stateManager.getModelForNode(matId) || this.stateManager.getActiveModel();
        if (targetModel) {
            this.stateManager.setModelStatus(targetModel.id, 'UNINITIALIZED');
            this.stateManager.healModelGraph(targetModel);
        }
        this.stateManager.pushState(state);
    }

    public destroy(): void {
        if (this.renderRafId !== null) {
            cancelAnimationFrame(this.renderRafId);
            this.renderRafId = null;
        }
        this.stateManager.offStateChange(this.stateListener);
        this.stateManager.offInPlaceParameterChange(this.inPlaceListener);
        this.stateManager.offSelectionChange(this.selectionListener);
        this.stateManager.offSliceSelectionChange(this.sliceSelectionListener);
        this.stateManager.offGaugeSelectionChange(this.gaugeSelectionListener);
        this.container.innerHTML = '';
    }
}
