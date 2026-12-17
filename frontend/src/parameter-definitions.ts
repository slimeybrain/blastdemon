/**
 * BlastDemon Parameter & Node Definitions Registry
 * Single Source of Truth (SSOT) for UI Parameter Popovers, Tooltips,
 * Physical Units, Governing Equations, and Node-Type Documentation.
 */

export type SolverScope = 'MPM' | 'SPH' | 'MPM+SPH' | 'FEM' | 'FV' | 'MPM+FEM' | 'MPM+FV' | 'FEM+FV' | 'ALL';

export interface ParameterDefinition {
    key: string;
    label: string;
    unit?: string;
    category?: string;
    shortDesc: string;
    detailedDesc: string;
    allowedValues?: string[];
    defaultVal?: any;
    solverScope?: SolverScope;
}

export interface NodeDefinition {
    type: string;
    title: string;
    category: string;
    shortDesc: string;
    fullDescHtml: string;
}

// ============================================================================
// 1. MASTER PARAMETER DEFINITIONS DICTIONARY
// ============================================================================

export const PARAMETER_DEFINITIONS: Record<string, ParameterDefinition> = {
    // --- Identification & Hierarchy ---
    'name': {
        key: 'name',
        label: 'Custom Entity Name',
        category: 'Identification & Hierarchy',
        shortDesc: 'User-defined custom identifier for the pipeline entity',
        detailedDesc: 'Custom alphanumeric name displayed across the Pipeline Browser, Visual Node Graph, and Property Inspector. Independent of immutable internal node IDs.'
    },
    'visible': {
        key: 'visible',
        label: 'Active in Viewport',
        category: 'Identification & Hierarchy',
        shortDesc: 'Controls whether this individual entity is rendered in 3D/2D viewports',
        detailedDesc: 'Single Source of Truth boolean flag governing the viewport visibility and rendering of this specific object or part. When disabled, the object, its wireframe, and its simulation particles or facets are excluded from the render pipeline without invalidating solver simulation state.',
        defaultVal: true
    },
    'hidden': {
        key: 'hidden',
        label: 'Hidden in Viewport',
        category: 'Identification & Hierarchy',
        shortDesc: 'Inverse visibility flag maintained for backward compatibility',
        detailedDesc: 'Complementary boolean flag to visible. When true, suppresses rendering of this entity across all viewports.',
        defaultVal: false
    },

    // --- Domain & Mesh Discretization ---
    'dimension': {
        key: 'dimension',
        label: 'Spatial Dimension',
        category: 'Domain & Discretization',
        shortDesc: 'Dimensionality of spatial domain',
        detailedDesc: 'Selects the spatial dimensionality of the Cartesian domain (1D line/radial, 2D planar/axisymmetric, 3D volume). Determines coordinate metric terms and flux divergence operators.'
    },
    'domain_radius': {
        key: 'domain_radius',
        label: 'Domain Radius (R_max)',
        unit: 'm',
        category: 'Domain & Discretization',
        shortDesc: 'Radial extent of 1D domain',
        detailedDesc: 'Maximum spatial coordinate (m) for 1D spherically symmetric or planar blast wave propagation. Must be large enough to contain shock expansion before boundary reflection.'
    },
    'cell_size': {
        key: 'cell_size',
        label: 'Cell Size (Δx / Δr / Δz)',
        unit: 'm',
        category: 'Domain & Discretization',
        shortDesc: 'Spatial grid cell resolution',
        detailedDesc: 'Uniform grid spacing (m) across spatial coordinates. Finer cell sizes resolve high-pressure shock gradients and boundary layers with higher fidelity at the cost of proportional O(Δx^(D+1)) compute time.'
    },
    'nx': {
        key: 'nx',
        label: 'Mesh Discretization X (Nx)',
        unit: 'dim',
        category: 'Domain & Discretization',
        shortDesc: 'Structural finite element subdivisions along X-axis / radial direction',
        detailedDesc: 'Specifies the number of finite element subdivisions along the local X coordinate axis (or radial division Nr for cylindrical bodies). Higher values resolve spatial stress gradients, bending moments, and shock wave reflection with higher fidelity, scaling element count by Nx × Ny × Nz.'
    },
    'ny': {
        key: 'ny',
        label: 'Mesh Discretization Y (Ny)',
        unit: 'dim',
        category: 'Domain & Discretization',
        shortDesc: 'Structural finite element subdivisions along Y-axis / circumferential direction',
        detailedDesc: 'Specifies the number of finite element subdivisions along the local Y coordinate axis (or circumferential division Nθ for cylindrical bodies). Higher values resolve transverse shear and in-plane membrane stresses across the solid mesh.'
    },
    'nz': {
        key: 'nz',
        label: 'Mesh Discretization Z (Nz)',
        unit: 'dim',
        category: 'Domain & Discretization',
        shortDesc: 'Structural finite element subdivisions along Z-axis / axial direction',
        detailedDesc: 'Specifies the number of finite element subdivisions along the local Z coordinate axis (or axial division Nz for cylindrical/beam geometries). Higher values resolve through-thickness spall, compressive shock waves, and axial flexure.'
    },
    'domain_mesh': {
        key: 'domain_mesh',
        label: 'Target 1D Domain Mesh',
        category: 'Domain & Discretization',
        shortDesc: 'Connected 1D spherical radial computational grid',
        detailedDesc: 'Selects the DomainMesh node defining radial outer extent (domain_radius), uniform radial cell size (dr), and outer boundary condition for the 1D spherical CFD solver.'
    },
    'left_bc': {
        key: 'left_bc',
        label: 'Inner Origin Boundary (r = 0)',
        category: 'Domain & Discretization',
        shortDesc: 'Spherical symmetry condition at radial origin r = 0',
        detailedDesc: 'At the 1D spherical origin (r = 0), exact radial symmetry (Reflecting, u_r = 0) is strictly enforced across ghost cells so pressure, density, and energy remain finite and smooth at the blast core.',
        allowedValues: ['Reflecting'],
        defaultVal: 'Reflecting'
    },
    'right_bc': {
        key: 'right_bc',
        label: 'Outer Radial Boundary (r = R)',
        category: 'Domain & Discretization',
        shortDesc: 'Boundary behavior at outer domain radius r = domain_radius',
        detailedDesc: 'Controls physical and solver behavior at r = domain_radius: Transmitting (non-reflecting zero-gradient outflow allowing shock waves to exit cleanly), Reflecting (rigid spherical containment wall where u_r = 0), or Terminate (automatically halts the 1D run cleanly the instant the leading shock reaches domain_radius, ideal for 1D-to-2D/3D remap staging).',
        allowedValues: ['Transmitting', 'Reflecting', 'Terminate'],
        defaultVal: 'Transmitting'
    },
    'x_min_bc': {
        key: 'x_min_bc',
        label: 'X-Min Boundary Condition',
        category: 'Domain & Discretization',
        shortDesc: 'Left-hand X-axis boundary condition',
        detailedDesc: 'Reflecting (solid wall/symmetry), Transmitting (outflow non-reflecting), or Terminate (absorption).'
    },
    'x_max_bc': {
        key: 'x_max_bc',
        label: 'X-Max Boundary Condition',
        category: 'Domain & Discretization',
        shortDesc: 'Right-hand X-axis boundary condition',
        detailedDesc: 'Reflecting (solid wall), Transmitting (outflow non-reflecting), or Terminate (absorption).'
    },
    'y_min_bc': {
        key: 'y_min_bc',
        label: 'Y-Min Boundary Condition',
        category: 'Domain & Discretization',
        shortDesc: 'Bottom Y-axis boundary condition',
        detailedDesc: 'Reflecting (ground reflection plane), Transmitting (ambient far-field), or Terminate.'
    },
    'y_max_bc': {
        key: 'y_max_bc',
        label: 'Y-Max Boundary Condition',
        category: 'Domain & Discretization',
        shortDesc: 'Top Y-axis boundary condition',
        detailedDesc: 'Reflecting (ceiling), Transmitting (open atmosphere), or Terminate.'
    },
    'z_min_bc': {
        key: 'z_min_bc',
        label: 'Z-Min Boundary Condition',
        category: 'Domain & Discretization',
        shortDesc: 'Axial minimum Z-axis boundary condition',
        detailedDesc: 'Reflecting (symmetry plane or ground), Transmitting (outflow), or Terminate.'
    },
    'z_max_bc': {
        key: 'z_max_bc',
        label: 'Z-Max Boundary Condition',
        category: 'Domain & Discretization',
        shortDesc: 'Axial maximum Z-axis boundary condition',
        detailedDesc: 'Reflecting (wall), Transmitting (open atmosphere), or Terminate.'
    },
    'bc_x_min': {
        key: 'bc_x_min',
        label: 'X-Min Face Boundary',
        category: 'Domain & Discretization',
        shortDesc: '3D Domain X-Min boundary condition',
        detailedDesc: 'West lateral boundary condition. In marine harbour models (spanning air, water, and seabed), setting to "Transmitting" executes Zonal Multi-Physics Radiation: characteristic Riemann outflow for the atmosphere and seawater, and Lysmer-Kuhlemeyer viscous dashpots for the geotechnical seabed. Setting to "Reflecting" models rigid quayside walls or closed wave flume boundaries.'
    },
    'bc_x_max': {
        key: 'bc_x_max',
        label: 'X-Max Face Boundary',
        category: 'Domain & Discretization',
        shortDesc: '3D Domain X-Max boundary condition',
        detailedDesc: 'East lateral boundary condition. In marine harbour models, setting to "Transmitting" executes Zonal Multi-Physics Radiation: characteristic Riemann outflow for the atmosphere and seawater, and Lysmer-Kuhlemeyer viscous dashpots for the geotechnical seabed. Setting to "Reflecting" models rigid quayside walls or closed wave flume boundaries.'
    },
    'bc_y_min': {
        key: 'bc_y_min',
        label: 'Y-Min Face Boundary',
        category: 'Domain & Discretization',
        shortDesc: '3D Domain Y-Min boundary condition',
        detailedDesc: 'South lateral boundary condition. In marine harbour models, setting to "Transmitting" executes Zonal Multi-Physics Radiation: characteristic Riemann outflow for the atmosphere and seawater, and Lysmer-Kuhlemeyer viscous dashpots for the geotechnical seabed. Setting to "Reflecting" models rigid quayside walls or closed wave flume boundaries.'
    },
    'bc_y_max': {
        key: 'bc_y_max',
        label: 'Y-Max Face Boundary',
        category: 'Domain & Discretization',
        shortDesc: '3D Domain Y-Max boundary condition',
        detailedDesc: 'North lateral boundary condition. In marine harbour models, setting to "Transmitting" executes Zonal Multi-Physics Radiation: characteristic Riemann outflow for the atmosphere and seawater, and Lysmer-Kuhlemeyer viscous dashpots for the geotechnical seabed. Setting to "Reflecting" models rigid quayside walls or closed wave flume boundaries.'
    },
    'bc_z_min': {
        key: 'bc_z_min',
        label: 'Z-Min Face Boundary',
        category: 'Domain & Discretization',
        shortDesc: '3D Domain Z-Min (Bottom) boundary condition',
        detailedDesc: 'Bottom vertical boundary condition (Z-Min face). Controls how particles, stress waves, and fluid fluxes interact with the floor of the 3D computational domain (e.g., Reflecting, Transmitting, Terminate, Sticky, FreeSlip, or Lysmer absorbing dashpots).'
    },
    'bc_z_max': {
        key: 'bc_z_max',
        label: 'Z-Max Face Boundary',
        category: 'Domain & Discretization',
        shortDesc: '3D Domain Z-Max (Top) boundary condition',
        detailedDesc: 'Top vertical boundary condition (Z-Max face). Controls how particles, stress waves, and fluid fluxes interact with the top of the 3D computational domain (e.g., Reflecting, Transmitting, Terminate, Sticky, FreeSlip, or Lysmer absorbing dashpots).'
    },
    'lysmer_rho': {
        key: 'lysmer_rho',
        label: 'Lysmer Boundary Density',
        unit: 'kg/m³',
        category: 'Boundary Mechanics',
        shortDesc: 'Continuum medium mass density for Lysmer-Kuhlemeyer viscous absorbing boundary dashpots',
        detailedDesc: 'Mass density (ρ, kg/m³) of the surrounding infinite half-space or unbounded medium (e.g. soil, rock, structural concrete, or fluid). Multiplied with longitudinal or shear wave speed to compute Lysmer-Kuhlemeyer viscous dashpot absorption impedances: z_p = ρ * c_p and z_s = ρ * c_s.'
    },
    'lysmer_cp': {
        key: 'lysmer_cp',
        label: 'Lysmer P-Wave Velocity',
        unit: 'm/s',
        category: 'Boundary Mechanics',
        shortDesc: 'Primary compressional (P) acoustic wave propagation speed for normal absorbing dashpots',
        detailedDesc: 'Compressional dilatational wave speed (c_p = √((K + 4/3 G) / ρ), m/s) governing normal traction absorption at transmitting boundaries: t_normal = -ρ * c_p * v_normal. Prevents high-energy blast shock and seismic P-waves from reflecting back into the computational grid.'
    },
    'lysmer_cs': {
        key: 'lysmer_cs',
        label: 'Lysmer S-Wave Velocity',
        unit: 'm/s',
        category: 'Boundary Mechanics',
        shortDesc: 'Secondary shear (S) acoustic wave propagation speed for tangential absorbing dashpots',
        detailedDesc: 'Shear wave speed (c_s = √(G / ρ), m/s) governing transverse shear traction absorption at transmitting boundaries: t_shear = -ρ * c_s * v_tangential. Completely absorbs incoming SV/SH and Rayleigh-type boundary waves.'
    },
    'lysmer_normal_relaxation': {
        key: 'lysmer_normal_relaxation',
        label: 'Lysmer Normal Relaxation Factor',
        unit: 'ratio',
        category: 'Boundary Mechanics',
        shortDesc: 'Dimensionless scaling multiplier on normal viscous impedance dashpots',
        detailedDesc: 'Empirical relaxation multiplier (typically 1.0) applied to the normal Lysmer impedance dashpot: C_n = normal_relaxation * ρ * c_p * Area. In MPM, unconditionally stable exponential momentum decay node.p *= exp(- (C_n / node.m) * dt) prevents spurious artificial wave reflections.'
    },
    'lysmer_shear_relaxation': {
        key: 'lysmer_shear_relaxation',
        label: 'Lysmer Shear Relaxation Factor',
        unit: 'ratio',
        category: 'Boundary Mechanics',
        shortDesc: 'Dimensionless scaling multiplier on tangential shear viscous impedance dashpots',
        detailedDesc: 'Empirical relaxation multiplier (typically 1.0) applied to the shear Lysmer impedance dashpot: C_s = shear_relaxation * ρ * c_s * Area. In MPM, unconditionally stable exponential momentum decay node.p *= exp(- (C_s / node.m) * dt) dampens transverse shear reflections.'
    },
    'lysmer_x_min': {
        key: 'lysmer_x_min',
        label: 'Lysmer Filter Box X-Min',
        unit: 'm',
        category: 'Boundary Mechanics',
        shortDesc: 'Minimum X-coordinate for spatial filtering of Lysmer dashpot nodes and faces',
        detailedDesc: 'Lower spatial bound along X-axis within which boundary nodes or surface facets receive Lysmer-Kuhlemeyer dashpot tractions. When unconstrained, dashpots apply across all outer domain boundary surfaces.'
    },
    'lysmer_x_max': {
        key: 'lysmer_x_max',
        label: 'Lysmer Filter Box X-Max',
        unit: 'm',
        category: 'Boundary Mechanics',
        shortDesc: 'Maximum X-coordinate for spatial filtering of Lysmer dashpot nodes and faces',
        detailedDesc: 'Upper spatial bound along X-axis within which boundary nodes or surface facets receive Lysmer-Kuhlemeyer dashpot tractions.'
    },
    'lysmer_y_min': {
        key: 'lysmer_y_min',
        label: 'Lysmer Filter Box Y-Min',
        unit: 'm',
        category: 'Boundary Mechanics',
        shortDesc: 'Minimum Y-coordinate for spatial filtering of Lysmer dashpot nodes and faces',
        detailedDesc: 'Lower spatial bound along Y-axis within which boundary nodes or surface facets receive Lysmer-Kuhlemeyer dashpot tractions.'
    },
    'lysmer_y_max': {
        key: 'lysmer_y_max',
        label: 'Lysmer Filter Box Y-Max',
        unit: 'm',
        category: 'Boundary Mechanics',
        shortDesc: 'Maximum Y-coordinate for spatial filtering of Lysmer dashpot nodes and faces',
        detailedDesc: 'Upper spatial bound along Y-axis within which boundary nodes or surface facets receive Lysmer-Kuhlemeyer dashpot tractions.'
    },
    'lysmer_z_min': {
        key: 'lysmer_z_min',
        label: 'Lysmer Filter Box Z-Min',
        unit: 'm',
        category: 'Boundary Mechanics',
        shortDesc: 'Minimum Z-coordinate for spatial filtering of Lysmer dashpot nodes and faces',
        detailedDesc: 'Lower spatial bound along Z-axis within which boundary nodes or surface facets receive Lysmer-Kuhlemeyer dashpot tractions.'
    },
    'lysmer_z_max': {
        key: 'lysmer_z_max',
        label: 'Lysmer Filter Box Z-Max',
        unit: 'm',
        category: 'Boundary Mechanics',
        shortDesc: 'Maximum Z-coordinate for spatial filtering of Lysmer dashpot nodes and faces',
        detailedDesc: 'Upper spatial bound along Z-axis within which boundary nodes or surface facets receive Lysmer-Kuhlemeyer dashpot tractions.'
    },
    'lysmer_tol': {
        key: 'lysmer_tol',
        label: 'Lysmer Spatial Filter Tolerance',
        unit: 'm',
        category: 'Boundary Mechanics',
        shortDesc: 'Geometric tolerance distance for identifying boundary-adjacent nodes and facets',
        detailedDesc: 'Distance threshold (m) used to identify whether an element face or boundary node lies on an outer boundary plane for attaching Lysmer-Kuhlemeyer dashpots.'
    },
    'hybrid_sleeve_radius': {
        key: 'hybrid_sleeve_radius',
        label: 'Zonal Sleeve Radius',
        unit: 'm',
        category: 'Zonal Coupling',
        shortDesc: 'Outer interface radius of the near-field Lagrangian MPM water sleeve',
        detailedDesc: 'Radius (R_sleeve, m) of the spherical near-field Lagrangian MPM domain. Inside this radius, high-strain hydrodynamics and structural fragments are captured with MPM; at this radius, the outgoing shock wave is handed off to the Eulerian CFD grid with zero acoustic impedance reflection.'
    },
    'hybrid_overlap_thickness': {
        key: 'hybrid_overlap_thickness',
        label: 'Zonal Overlap Thickness',
        unit: 'm',
        category: 'Zonal Coupling',
        shortDesc: 'Radial thickness of the two-way boundary overlap handoff band',
        detailedDesc: 'Radial thickness (ΔR_overlap ≈ 3 * dx, m) connecting the near-field MPM sleeve and far-field Eulerian grid. Within this annular shell, Hermite partition-of-unity blending smoothly deposits particle momentum and mass fluxes into Eulerian cells while feeding back exterior acoustic pressure.'
    },
    'hybrid_subcycles': {
        key: 'hybrid_subcycles',
        label: 'Zonal Subcycle Count',
        unit: 'steps',
        category: 'Zonal Coupling',
        shortDesc: 'Number of MPM micro-steps executed per Eulerian CFD macro-step',
        detailedDesc: 'Multi-rate subcycling integer ratio N_subcycles = ceil(dt_macro / dt_micro). Allows the near-field MPM sleeve to resolve ultra-fast shock fronts at small timesteps while the large Eulerian CFD domain advances at larger macro-steps with exact symplectic momentum conservation.'
    },
    'hybrid_macro_dt': {
        key: 'hybrid_macro_dt',
        label: 'Zonal Macro Timestep',
        unit: 's',
        category: 'Zonal Coupling',
        shortDesc: 'Target macro integration timestep for Eulerian CFD far-field domain',
        detailedDesc: 'Macro timestep (dt_macro, s) governing the far-field Eulerian mesh advance. Micro-steps of the near-field MPM sleeve are accumulated over this duration before injecting blended boundary fluxes into the CFD grid.'
    },
    'bc_r_min': {
        key: 'bc_r_min',
        label: 'R-Min Boundary (Axis)',
        category: 'Domain & Discretization',
        shortDesc: '2D Axisymmetric symmetry axis (r=0)',
        detailedDesc: 'Must be set to Reflecting for physical axisymmetric symmetry along the central centerline r=0.'
    },
    'bc_r_max': {
        key: 'bc_r_max',
        label: 'R-Max Boundary',
        category: 'Domain & Discretization',
        shortDesc: '2D Radial outer boundary condition',
        detailedDesc: 'Reflecting (outer cylindrical enclosure) or Terminate/Transmitting (open ambient atmosphere).'
    },
    'max_r': {
        key: 'max_r',
        label: 'Max Radius (R_max)',
        unit: 'm',
        category: 'Domain & Discretization',
        shortDesc: '2D Axisymmetric domain radial extent',
        detailedDesc: 'Maximum radial extent of the 2D cylindrical grid (m) from the centerline r=0.'
    },
    'max_z': {
        key: 'max_z',
        label: 'Max Length (Z_max)',
        unit: 'm',
        category: 'Domain & Discretization',
        shortDesc: '2D Axisymmetric domain axial height',
        detailedDesc: 'Maximum axial coordinate extent of the 2D grid (m) along the Z-axis.'
    },
    'xmin': {
        key: 'xmin',
        label: 'X-Min Coordinate',
        unit: 'm',
        category: 'Domain & Discretization',
        shortDesc: '3D Domain lower X bound',
        detailedDesc: 'Minimum spatial coordinate along the Cartesian X-axis in meters.'
    },
    'xmax': {
        key: 'xmax',
        label: 'X-Max Coordinate',
        unit: 'm',
        category: 'Domain & Discretization',
        shortDesc: '3D Domain upper X bound',
        detailedDesc: 'Maximum spatial coordinate along the Cartesian X-axis in meters.'
    },
    'ymin': {
        key: 'ymin',
        label: 'Y-Min Coordinate',
        unit: 'm',
        category: 'Domain & Discretization',
        shortDesc: '3D Domain lower Y bound',
        detailedDesc: 'Minimum spatial coordinate along the Cartesian Y-axis in meters.'
    },
    'ymax': {
        key: 'ymax',
        label: 'Y-Max Coordinate',
        unit: 'm',
        category: 'Domain & Discretization',
        shortDesc: '3D Domain upper Y bound',
        detailedDesc: 'Maximum spatial coordinate along the Cartesian Y-axis in meters.'
    },
    'zmin': {
        key: 'zmin',
        label: 'Z-Min Coordinate',
        unit: 'm',
        category: 'Domain & Discretization',
        shortDesc: '3D Domain lower Z bound',
        detailedDesc: 'Minimum spatial coordinate along the Cartesian Z-axis in meters.'
    },
    'zmax': {
        key: 'zmax',
        label: 'Z-Max Coordinate',
        unit: 'm',
        category: 'Domain & Discretization',
        shortDesc: '3D Domain upper Z bound',
        detailedDesc: 'Maximum spatial coordinate along the Cartesian Z-axis in meters.'
    },
    'coordinate_system': {
        key: 'coordinate_system',
        label: 'Coordinate System',
        category: 'Domain & Discretization',
        shortDesc: '2D Coordinate formulation',
        detailedDesc: 'Axisymmetric (cylindrical r-z coordinates with 2πr geometric metric terms) or Cartesian (planar x-y slab).'
    },

    // --- CFD Solver Numerics & Execution ---
    'cfl': {
        key: 'cfl',
        label: 'CFL Number (Courant Safety)',
        unit: 'dim',
        category: 'Solver Numerics',
        shortDesc: 'Courant-Friedrichs-Lewy stability factor (0.40–0.60 typical)',
        detailedDesc: 'Governs adaptive timestep selection Δt = CFL · Δt_critical across Eulerian CFD, Lagrangian MPM, and FEM solvers with internal multi-dimensional geometric corrections. In coupled FSI models, the Coupler node serves as the single source of truth for CFL.'
    },
    'endtime': {
        key: 'endtime',
        label: 'Simulation End Time (t_end)',
        unit: 's',
        category: 'Solver Numerics',
        shortDesc: 'Target physical termination time (or Stage 1 remap handoff time)',
        detailedDesc: 'Physical simulation duration in seconds at which time integration completes. In multi-stage Remap pipelines (1D -> 2D or 1D -> 3D), the upstream Stage 1 solver endtime defines the exact physical handoff time t_remap prior to shock contact with solid obstacles or ground planes.'
    },
    'init_mode': {
        key: 'init_mode',
        label: 'Initialization Mode',
        category: 'Solver Numerics',
        shortDesc: 'Simulation starting condition source',
        detailedDesc: 'Multi-Material JWL (full multi-component detonation products + unreacted high explosive + ambient air), Ideal Gas (hot compressed gas burst), From1D (remap converged 1D spherical blast wave onto 2D/3D mesh), From2D (revolve 2D axisymmetric blast onto 3D), From3D (conservative 3D-to-3D remap onto a new 3D mesh/domain), or Hydrostatic_Stratified_3D (exact 3-zone closed-form hydrostatic air-water column and geostatic K0 sediment equilibrium).',
        allowedValues: ['From1D', 'From2D', 'From3D', 'Multi-Material JWL', 'Ideal Gas', 'Hydrostatic_Stratified_3D'],
        defaultVal: 'Multi-Material JWL'
    },
    'flux_scheme': {
        key: 'flux_scheme',
        label: 'Riemann Flux Splitting',
        category: 'Solver Numerics',
        shortDesc: 'Numerical flux solver across cell interfaces',
        detailedDesc: 'AUSM+ (Advection Upstream Splitting Method - sharp shock resolution, low numerical dissipation, exact contact surface tracking) or Rusanov (Local Lax-Friedrichs - highly robust, diffusive for extreme Mach shocks).',
        allowedValues: ['AUSM+', 'Rusanov'],
        defaultVal: 'AUSM+'
    },
    'spatial_order': {
        key: 'spatial_order',
        label: 'Spatial Reconstruction Order',
        category: 'Solver Numerics',
        shortDesc: 'Order of spatial polynomial reconstruction',
        detailedDesc: '1st-Order (piecewise constant donor cell), 2nd-Order (piecewise linear MUSCL with Minmod/Van Leer slope limiters), or 3rd-Order (piecewise parabolic/WENO reconstruction).',
        allowedValues: ['1', '2', '3', '5'],
        defaultVal: 2
    },
    'temporal_order': {
        key: 'temporal_order',
        label: 'Time Integration Order',
        category: 'Solver Numerics',
        shortDesc: 'Order of temporal integration accuracy',
        detailedDesc: 'Mathematical temporal accuracy order: 2 = 2nd-order (MUSCL-Hancock, ADER-2, or SSP-RK2), 3 = 3rd-order (ADER-3 or SSP-RK3). Use space_time_scheme to select the specific formulation.',
        allowedValues: ['1', '2', '3'],
        defaultVal: 2
    },
    'space_time_scheme': {
        key: 'space_time_scheme',
        label: 'Space-Time Scheme',
        category: 'Solver Numerics',
        shortDesc: 'Coupled spatial-temporal accuracy formulation',
        detailedDesc: 'For CFD: MUSCL-Hancock (2nd-Order Space/Time), ADER-2 (2nd-Order Cauchy-Kowalevski single-stage), or ADER-3 (3rd-Order Space/Time). For MPM: Leapfrog (2nd-Order Symplectic), RK2 (2nd-Order Predictor-Corrector), USL (Update Stress Last), or USF (Update Stress First).',
        allowedValues: ['ADER-2 (2nd-Order Space/Time)', 'ADER-3 (3rd-Order Space/Time)', 'MUSCL-Hancock (2nd-Order Space/Time)', 'Leapfrog', 'RK2', 'USL', 'USF'],
        defaultVal: 'ADER-2 (2nd-Order Space/Time)'
    },
    'device': {
        key: 'device',
        label: 'Compute Target Device',
        category: 'Hardware & Execution',
        shortDesc: 'Hardware architecture for solver execution',
        detailedDesc: 'CPU (multi-threaded via OpenMP SIMD loops) or CUDA GPU (massively parallel CUDA kernels with coalesced global memory access). Synchronized across coupled multi-physics solvers.',
        allowedValues: ['cuda', 'cpu'],
        defaultVal: 'cuda'
    },
    'precision': {
        key: 'precision',
        label: 'Floating-Point Precision',
        category: 'Hardware & Execution',
        shortDesc: 'IEEE 754 floating-point format',
        detailedDesc: 'Single (FP32 - 2x faster GPU throughput, half memory footprint) or Double (FP64 - high numerical precision for sensitive conservation metrics).',
        allowedValues: ['single', 'double'],
        defaultVal: 'single'
    },
    'telemetry_mode': {
        key: 'telemetry_mode',
        label: 'Telemetry Stream Mode',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Websocket telemetry broadcast rate',
        detailedDesc: 'Controls live telemetry streaming frequency: Enabled (full speed ~60 Hz), Throttled (1 Hz / 0.2 Hz for reduced network overhead), or Disabled.',
        allowedValues: ['Enabled', 'Throttled (1 Hz)', 'Throttled (0.2 Hz)', 'Disabled'],
        defaultVal: 'Enabled'
    },
    'telemetry_interval_ms': {
        key: 'telemetry_interval_ms',
        label: 'Telemetry Interval',
        unit: 'ms',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Milliseconds between telemetry broadcasts',
        detailedDesc: 'Target wall-clock period (ms) between WebSocket live state broadcasts sent to the web interface.'
    },
    'enable_gauges': {
        key: 'enable_gauges',
        label: 'Virtual Sensor Gauges',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Enable point history sensor recording',
        detailedDesc: 'Activates virtual sensor probe recording (pressure, density, impulse, overpressure) at discrete spatial coordinates over time.',
        allowedValues: ['Enabled', 'Disabled'],
        defaultVal: 'Enabled'
    },
    'enable_vtk': {
        key: 'enable_vtk',
        label: 'VTK Disk Snapshot Export',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Enable saving VTK XML files to disk',
        detailedDesc: 'Enables background streaming of simulation snapshots in VTK XML format (.vtu / .pvd) for ParaView / VisIt post-processing.'
    },

    // --- Material EOS & Explosives ---
    'material': {
        key: 'material',
        label: 'Material Source',
        category: 'Material EOS',
        shortDesc: 'Linked Material node defining thermodynamic and constitutive equation of state',
        detailedDesc: 'Selects the specific Material node providing equation of state (JWL Detonation Gas, Ideal Gas Blast, Elasticity, Plasticity, or Concrete Failure) to this charge or object entity.'
    },
    'material_type': {
        key: 'material_type',
        label: 'Material Formulation',
        category: 'Material EOS',
        shortDesc: 'Equation of state model type',
        detailedDesc: 'Air (Ideal Gas gamma-law EOS), JWL Charge (Jones-Wilkins-Lee empirical explosive expansion EOS), or Ideal Gas Charge (simplified gamma-law hot gas blast source).'
    },
    'composition': {
        key: 'composition',
        label: 'Explosive Composition',
        category: 'Material EOS',
        shortDesc: 'High-explosive chemical formulation',
        detailedDesc: 'Selects pre-calibrated Chapman-Jouguet detonation and JWL parameters from LLNL / Demolition range databases (TNT, C-4, Composition B, PBX 9501, Nitromethane, ANFO, PETN, RDX, etc., or Custom).'
    },
    'atm_pressure': {
        key: 'atm_pressure',
        label: 'Atmospheric Pressure (p_atm)',
        unit: 'Pa',
        category: 'Material EOS',
        shortDesc: 'Ambient initial pressure',
        detailedDesc: 'Ambient baseline atmospheric pressure (Pa). Standard sea-level reference is 101,325 Pa (1.01325 bar / 14.7 psi).'
    },
    'atm_temperature': {
        key: 'atm_temperature',
        label: 'Atmospheric Temperature (T_atm)',
        unit: 'K',
        category: 'Material EOS',
        shortDesc: 'Ambient initial temperature',
        detailedDesc: 'Ambient baseline temperature (K). Standard ambient reference is 288.15 K (15°C).'
    },
    'initial_temperature': {
        key: 'initial_temperature',
        label: 'Initial Temperature (T₀)',
        unit: 'K',
        category: 'Material EOS',
        shortDesc: 'Initial thermodynamic temperature of the material',
        detailedDesc: 'Thermodynamic initial reference temperature (Kelvin). For atmospheric air, couples with atm_pressure via the Ideal Gas Law (rho = p / (R_specific * T)). For liquid water, defines the quiescent seawater/freshwater baseline. For solids (metals, concrete, soil), sets initial particle/element temperature and Johnson-Cook thermal softening reference temperature T_ref. For energetic materials, represents the pre-detonation storage temperature of the unreacted solid reactant prior to shock initiation or thermal auto-ignition.'
    },
    'gamma': {
        key: 'gamma',
        label: 'Adiabatic Ratio of Specific Heats (γ)',
        unit: 'dim',
        category: 'Material EOS',
        shortDesc: 'Specific heat ratio Cp / Cv',
        detailedDesc: 'Dimensionless ratio of specific heats gamma = Cp / Cv. Standard value for dry diatomic air is 1.40; detonation product gases typically range from 1.25 to 1.35.'
    },
    'rho': {
        key: 'rho',
        label: 'Unreacted Solid Density (ρ₀)',
        unit: 'kg/m³',
        category: 'Material EOS',
        shortDesc: 'Initial high-explosive mass density',
        detailedDesc: 'Solid packed density of the high-explosive charge (kg/m³). E.g. TNT = 1630 kg/m³, Composition B = 1717 kg/m³, PBX 9501 = 1830 kg/m³.'
    },
    'detonation_energy': {
        key: 'detonation_energy',
        label: 'Detonation Energy (E₀)',
        unit: 'J/kg',
        category: 'Material EOS',
        shortDesc: 'Specific Chapman-Jouguet heat of detonation',
        detailedDesc: 'Specific chemical energy released per unit mass upon detonation (J/kg). TNT reference is 4.29 × 10⁶ J/kg (4.29 MJ/kg).'
    },
    'det_vel': {
        key: 'det_vel',
        label: 'Detonation Velocity (D_CJ)',
        unit: 'm/s',
        category: 'Material EOS',
        shortDesc: 'Chapman-Jouguet detonation wave speed',
        detailedDesc: 'Steady-state Chapman-Jouguet detonation wave velocity (m/s). Governs the rate of unreacted solid consumption into high-pressure detonation gas.'
    },
    'jwl_A': {
        key: 'jwl_A',
        label: 'JWL Coefficient A',
        unit: 'Pa',
        category: 'Material EOS',
        shortDesc: 'Leading high-pressure JWL exponent coefficient',
        detailedDesc: 'Empirical JWL equation of state leading pressure constant A (Pa). Governs initial ultra-high pressure expansion behavior near the Chapman-Jouguet state.'
    },
    'jwl_B': {
        key: 'jwl_B',
        label: 'JWL Coefficient B',
        unit: 'Pa',
        category: 'Material EOS',
        shortDesc: 'Intermediate expansion JWL coefficient',
        detailedDesc: 'Empirical JWL intermediate pressure constant B (Pa). Governs intermediate pressure regime during product gas volume expansion.'
    },
    'jwl_R1': {
        key: 'jwl_R1',
        label: 'JWL Exponent R₁',
        unit: 'dim',
        category: 'Material EOS',
        shortDesc: 'Primary dimensionless JWL decay rate',
        detailedDesc: 'Dimensionless decay exponent R1 in the term A · exp(-R1 · V). Typically ranges between 4.0 and 5.0.'
    },
    'jwl_R2': {
        key: 'jwl_R2',
        label: 'JWL Exponent R₂',
        unit: 'dim',
        category: 'Material EOS',
        shortDesc: 'Secondary dimensionless JWL decay rate',
        detailedDesc: 'Dimensionless decay exponent R2 in the term B · exp(-R2 · V). Typically ranges between 0.90 and 1.50.'
    },
    'jwl_omega': {
        key: 'jwl_omega',
        label: 'JWL Fractional Grüneisen (ω)',
        unit: 'dim',
        category: 'Material EOS',
        shortDesc: 'Low-pressure asymptotic ideal gas term',
        detailedDesc: 'Dimensionless fractional Grüneisen parameter omega in the JWL EOS term (omega · e / V). Typically 0.25–0.38.'
    },
    'afterburn_enabled': {
        key: 'afterburn_enabled',
        label: 'Enable Afterburn',
        category: 'Material EOS',
        shortDesc: 'Secondary aerobic combustion of detonation products',
        detailedDesc: 'Enables turbulent aerobic secondary combustion (afterburn) between fuel-rich detonation products and ambient atmospheric oxygen.'
    },
    'afterburn_energy': {
        key: 'afterburn_energy',
        label: 'Afterburn Energy (Q_ab)',
        unit: 'J/kg',
        category: 'Material EOS',
        shortDesc: 'Specific chemical heat of secondary combustion',
        detailedDesc: 'Specific chemical afterburn energy release Q_ab (J/kg of explosive detonation products) from secondary oxidation with air. For TNT, empirical LLNL calorimetry gives Q_ab ≈ 1.071e7 J/kg (or 1.001e7 J/kg in Schwer/Kim et al.).'
    },
    'afterburn_fuel_fraction': {
        key: 'afterburn_fuel_fraction',
        label: 'Combustible Fuel Fraction (f_fuel)',
        unit: 'dim',
        category: 'Material EOS',
        shortDesc: 'Mass fraction of combustible fuel in JWL products',
        detailedDesc: 'Mass fraction of detonation products available for secondary combustion with air (0.0 to 1.0). For TNT, approximately 0.35.'
    },
    'afterburn_stoich_ratio': {
        key: 'afterburn_stoich_ratio',
        label: 'Stoichiometric Air Ratio (s_ratio)',
        unit: 'dim',
        category: 'Material EOS',
        shortDesc: 'Stoichiometric mass ratio of air to unburned fuel',
        detailedDesc: 'Mass of atmospheric air required to stoichiometrically burn unit mass of fuel (kg air / kg fuel). For hydrocarbon/carbonaceous products, typically 2.5 to 2.8.'
    },
    'afterburn_ignition_temp': {
        key: 'afterburn_ignition_temp',
        label: 'Ignition Temperature (T_ign)',
        unit: 'K',
        category: 'Material EOS',
        shortDesc: 'Autoignition temperature threshold for secondary burn',
        detailedDesc: 'Minimum mixture temperature threshold (K) required to initiate exothermic afterburn kinetics. Default 600 K prevents premature quenching during blast PdV work expansion.'
    },
    'afterburn_tau_chem': {
        key: 'afterburn_tau_chem',
        label: 'Chemical Timescale (τ_chem)',
        unit: 's',
        category: 'Material EOS',
        shortDesc: 'High-temperature chemical kinetics reaction timescale',
        detailedDesc: 'Characteristic timescale (s) for finite-rate chemical reaction kinetics after autoignition (typically 1.0e-5 s).'
    },
    'afterburn_c_edc': {
        key: 'afterburn_c_edc',
        label: 'EDC Mixing Coefficient (C_edc)',
        unit: 'dim',
        category: 'Material EOS',
        shortDesc: 'Turbulent Eddy Dissipation Concept mixing intensity coefficient',
        detailedDesc: 'Non-dimensional coefficient C_edc scaling local turbulent vorticity and strain rate into interfacial mixing frequency k_mix = max(1/tau_expansion, C_edc * omega). Eliminates arbitrary manual tuning; default 0.15 based on Magnussen-Hjertager EDC theory.'
    },
    'afterburn_tau_expansion': {
        key: 'afterburn_tau_expansion',
        label: 'Fireball Expansion Timescale (τ_expansion)',
        unit: 's',
        category: 'Material EOS',
        shortDesc: 'Physical timescale of fireball expansion (0 = Auto Taylor-Sedov scaling across 1g to 1MT)',
        detailedDesc: 'Timescale tau_expansion (s) characterizing early-time laminar expansion and contact surface diffusion before turbulent shear fully develops. When set to 0 (default), the solver automatically evaluates the scale-invariant fireball expansion timescale (tau ≈ 0.16 * R_sedov / c_ambient) yielding physical expansion times from 0.5 ms (1 g) to 4.2 ms (2 kg) to 1.6 s (1 MT). Positive values manually override this timescale.'
    },
    'afterburn_ambient_o2_fraction': {
        key: 'afterburn_ambient_o2_fraction',
        label: 'Ambient O₂ Mass Fraction (f_O2)',
        unit: 'dim',
        category: 'Material EOS',
        shortDesc: 'Oxygen mass fraction in the surrounding ambient medium',
        detailedDesc: 'Mass fraction of diatomic oxygen O2 available in the ambient atmosphere. Standard atmospheric air is 0.233. For pure nitrogen or inert gases (N2, Ar, He), this is 0.0 (strictly extinguishing secondary afterburn). For pure oxygen, this is 1.0.'
    },
    'ideal_gamma': {
        key: 'ideal_gamma',
        label: 'Ideal Gas Gamma (γ)',
        unit: 'dim',
        category: 'Material EOS',
        shortDesc: 'Adiabatic index for ideal explosive model',
        detailedDesc: 'Ratio of specific heats for the Ideal Gas Charge model (typically 1.40).'
    },
    'ideal_rho_0': {
        key: 'ideal_rho_0',
        label: 'Ideal Charge Density (ρ₀)',
        unit: 'kg/m³',
        category: 'Material EOS',
        shortDesc: 'Initial density for ideal explosive gas',
        detailedDesc: 'Initial packed gas density (kg/m³) for ideal gas burst models.'
    },
    'ideal_e_0': {
        key: 'ideal_e_0',
        label: 'Ideal Charge Specific Energy (e₀)',
        unit: 'J/kg',
        category: 'Material EOS',
        shortDesc: 'Initial specific internal energy',
        detailedDesc: 'Specific thermal energy (J/kg) in the ideal gas burst initial state.'
    },

    // --- Charge Morphology & Geometry ---
    'charge_mass': {
        key: 'charge_mass',
        label: 'Charge Mass (M)',
        unit: 'kg',
        category: 'Charge Geometry',
        shortDesc: 'Total mass of high-explosive',
        detailedDesc: 'Total mass of explosive material in kilograms (kg). Automatically synchronizes with charge dimensions and material density.'
    },
    'charge_shape': {
        key: 'charge_shape',
        label: 'Charge Shape',
        category: 'Charge Geometry',
        shortDesc: 'Geometric morphology of charge',
        detailedDesc: 'Sphere (isotropic 1D/2D/3D expansion), Cylinder (directional blast with end-jetting), or Block (Cartesian cuboid slab).'
    },
    'charge_radius': {
        key: 'charge_radius',
        label: 'Charge Radius (R)',
        unit: 'm',
        category: 'Charge Geometry',
        shortDesc: 'Radius of sphere or cylinder',
        detailedDesc: 'Physical outer radius of the spherical or cylindrical explosive charge in meters.'
    },
    'charge_height': {
        key: 'charge_height',
        label: 'Charge Length / Height (H)',
        unit: 'm',
        category: 'Charge Geometry',
        shortDesc: 'Axial length of cylindrical charge',
        detailedDesc: 'Total axial length of cylindrical explosive charge in meters.'
    },
    'charge_aspect_ratio': {
        key: 'charge_aspect_ratio',
        label: 'Aspect Ratio (L/D)',
        unit: 'dim',
        category: 'Charge Geometry',
        shortDesc: 'Length-to-diameter ratio',
        detailedDesc: 'Dimensionless ratio of cylinder length to cylinder diameter (L/D).'
    },
    'charge_r': {
        key: 'charge_r',
        label: 'Charge Center R',
        unit: 'm',
        category: 'Charge Geometry',
        shortDesc: 'Radial position of charge centroid',
        detailedDesc: 'Radial coordinate (m) of charge center in 2D axisymmetric domain.'
    },
    'charge_z': {
        key: 'charge_z',
        label: 'Charge Center Z',
        unit: 'm',
        category: 'Charge Geometry',
        shortDesc: 'Axial position of charge centroid',
        detailedDesc: 'Axial coordinate (m) of charge center in 2D or 3D domain.'
    },
    'charge_x': {
        key: 'charge_x',
        label: 'Charge Center X',
        unit: 'm',
        category: 'Charge Geometry',
        shortDesc: 'X-coordinate of charge centroid',
        detailedDesc: 'Cartesian X-coordinate (m) of charge centroid in 3D domain.'
    },
    'charge_y': {
        key: 'charge_y',
        label: 'Charge Center Y',
        unit: 'm',
        category: 'Charge Geometry',
        shortDesc: 'Y-coordinate of charge centroid',
        detailedDesc: 'Cartesian Y-coordinate (m) of charge centroid in 3D domain.'
    },
    'charge_lx': {
        key: 'charge_lx',
        label: 'Charge Dimension X (L_x)',
        unit: 'm',
        category: 'Charge Geometry',
        shortDesc: 'Block charge length along X',
        detailedDesc: 'Full side length of rectangular cuboid charge along X-axis in meters.'
    },
    'charge_ly': {
        key: 'charge_ly',
        label: 'Charge Dimension Y (L_y)',
        unit: 'm',
        category: 'Charge Geometry',
        shortDesc: 'Block charge length along Y',
        detailedDesc: 'Full side length of rectangular cuboid charge along Y-axis in meters.'
    },
    'charge_lz': {
        key: 'charge_lz',
        label: 'Charge Dimension Z (L_z)',
        unit: 'm',
        category: 'Charge Geometry',
        shortDesc: 'Block charge length along Z',
        detailedDesc: 'Full side length of rectangular cuboid charge along Z-axis in meters.'
    },
    'charge_rot_x': {
        key: 'charge_rot_x',
        label: 'Charge Rotation X',
        unit: 'deg',
        category: 'Charge Geometry',
        shortDesc: 'Euler roll angle around X-axis',
        detailedDesc: 'Rotation angle (degrees) of charge principal axis around X-axis.'
    },
    'charge_rot_y': {
        key: 'charge_rot_y',
        label: 'Charge Rotation Y',
        unit: 'deg',
        category: 'Charge Geometry',
        shortDesc: 'Euler pitch angle around Y-axis',
        detailedDesc: 'Rotation angle (degrees) of charge principal axis around Y-axis.'
    },
    'charge_rot_z': {
        key: 'charge_rot_z',
        label: 'Charge Rotation Z',
        unit: 'deg',
        category: 'Charge Geometry',
        shortDesc: 'Euler yaw angle around Z-axis',
        detailedDesc: 'Rotation angle (degrees) of charge principal axis around Z-axis.'
    },

    // --- Detonator Point Sources ---
    'detonator_r': {
        key: 'detonator_r',
        label: 'Detonator R Position',
        unit: 'm',
        category: 'Detonator',
        shortDesc: 'Radial coordinate of detonation initiation',
        detailedDesc: 'Radial position (m) in 2D r-z space where high-explosive ignition kernel is seeded.'
    },
    'detonator_z': {
        key: 'detonator_z',
        label: 'Detonator Z Position',
        unit: 'm',
        category: 'Detonator',
        shortDesc: 'Axial coordinate of detonation initiation',
        detailedDesc: 'Axial position (m) where high-explosive ignition kernel is seeded.'
    },
    'detonator_radius': {
        key: 'detonator_radius',
        label: 'Detonator Kernel Radius',
        unit: 'm',
        category: 'Detonator',
        shortDesc: 'Radius of initial detonation hotspot',
        detailedDesc: 'Initial hot-spot ignition radius (m). Must span at least 1–2 grid cells to ensure smooth numerical wave formation.'
    },
    'detonator_x': {
        key: 'detonator_x',
        label: 'Detonator X Position',
        unit: 'm',
        category: 'Detonator',
        shortDesc: 'Cartesian X coordinate of detonation point',
        detailedDesc: 'X-coordinate (m) of detonation point source in 3D Cartesian space.'
    },
    'detonator_y': {
        key: 'detonator_y',
        label: 'Detonator Y Position',
        unit: 'm',
        category: 'Detonator',
        shortDesc: 'Cartesian Y coordinate of detonation point',
        detailedDesc: 'Y-coordinate (m) of detonation point source in 3D Cartesian space.'
    },
    'detonator_time': {
        key: 'detonator_time',
        label: 'Detonation Delay Time',
        unit: 's',
        category: 'Detonator',
        shortDesc: 'Physical time delay prior to detonation initiation',
        detailedDesc: 'Simulation time (seconds) at which point detonation is triggered. Defaults to 0.0 for immediate initiation.'
    },
    'time_delay': {
        key: 'time_delay',
        label: 'Detonation Time Delay',
        unit: 's',
        category: 'Detonator',
        shortDesc: 'Physical time delay prior to detonation initiation',
        detailedDesc: 'Simulation time (seconds) at which point detonation is triggered. Defaults to 0.0 for immediate initiation. For moving munitions or delayed explosive sequencing, initiation occurs at the updated detonator position at t = time_delay.'
    },
    'track_mpm_velocity': {
        key: 'track_mpm_velocity',
        label: 'Track MPM Velocity',
        unit: '',
        category: 'Detonator',
        shortDesc: 'Move detonator with underlying MPM grid velocity',
        detailedDesc: 'When enabled, the detonator advects continuously through the continuum domain matching the instantaneous background MPM grid velocity interpolated at the detonator location. If an explosive body or projectile has an initial velocity or accelerates dynamically, the detonator remains fixed relative to the material at its initial location and detonates from its updated position at t = time_delay. When disabled, the detonator remains fixed at its initial spatial coordinates.'
    },
    'target_domain': {
        key: 'target_domain',
        label: 'Target Domain / Solver',
        unit: '',
        category: 'Wiring & Connectivity',
        shortDesc: 'Physics solver domain connected to this entity in the model DAG',
        detailedDesc: 'Selects the target physics domain (such as MPMDomain3D, CFDSolver3D, or FEMDomain3D) that receives spatial point initiation, boundary conditions, or body particles from this entity.'
    },
    'connected_detonators': {
        key: 'connected_detonators',
        label: 'Connected Detonator',
        unit: '',
        category: 'Point Detonator & Ignition',
        shortDesc: 'Point source detonator locations wired to this physics domain',
        detailedDesc: 'Lists point-source detonator nodes wired to this solver domain. Initiates hot-spot ignition for CREST reactive burn in MPM or high-pressure gas seeding in Eulerian CFD.'
    },
    'ambient_air_material': {
        key: 'ambient_air_material',
        label: 'Ambient Air Material',
        unit: '',
        category: 'Atmospheric State & Air',
        shortDesc: 'Ambient atmospheric air material wired to this Eulerian CFD solver domain',
        detailedDesc: 'Specifies the constitutive Material node (typically Ideal Gas with sea-level ambient atmospheric properties: rho = 1.225 kg/m³, P0 = 101325 Pa, T0 = 288.15 K, gamma = 1.40) that fills the background mesh cells outside the charge region.'
    },
    'explosive_charge': {
        key: 'explosive_charge',
        label: 'High-Explosive Charge',
        unit: '',
        category: 'Energetic Source & Charge',
        shortDesc: 'High-explosive charge node wired into this Eulerian CFD solver domain',
        detailedDesc: 'Selects the Charge node (Charge1D, Charge2D, or Charge3D) coupled to this CFD solver domain, defining the explosive mass, spatial geometry, and constitutive detonation products EOS.'
    },
    'ambient_air_target': {
        key: 'ambient_air_target',
        label: 'Ambient Air Target Domain',
        unit: '',
        category: 'Wiring & Connectivity',
        shortDesc: 'Eulerian CFD solver domain utilizing this material as background ambient air',
        detailedDesc: 'Selects the Eulerian CFD solver domain (CFDSolver, CFDSolver2D, or CFDSolver3D) that receives this Ideal Gas material to initialize ambient atmospheric pressure and density across background mesh cells.'
    },

    // --- Solution Remapping ---
    'explosive_r': {
        key: 'explosive_r',
        label: 'Remap Origin R',
        unit: 'm',
        category: 'Remapping Pipeline',
        shortDesc: 'Radial location of remapped blast origin',
        detailedDesc: 'Radial origin coordinate (m) where the 1D spherical blast wave profile is mapped onto the 2D mesh.'
    },
    'explosive_z': {
        key: 'explosive_z',
        label: 'Remap Origin Z',
        unit: 'm',
        category: 'Remapping Pipeline',
        shortDesc: 'Axial location of remapped blast origin',
        detailedDesc: 'Axial origin coordinate (m) where the 1D/2D blast wave profile is mapped onto the destination mesh.'
    },
    'explosive_x': {
        key: 'explosive_x',
        label: 'Remap Origin X',
        unit: 'm',
        category: 'Remapping Pipeline',
        shortDesc: 'X coordinate of remapped blast origin',
        detailedDesc: 'Cartesian X coordinate (m) where the 1D/2D blast profile is centered in 3D space.'
    },
    'explosive_y': {
        key: 'explosive_y',
        label: 'Remap Origin Y',
        unit: 'm',
        category: 'Remapping Pipeline',
        shortDesc: 'Y coordinate of remapped blast origin',
        detailedDesc: 'Cartesian Y coordinate (m) where the 1D/2D blast profile is centered in 3D space.'
    },
    'source_model_id': {
        key: 'source_model_id',
        label: 'Upstream Source Simulation Model',
        category: 'Remapping Pipeline',
        shortDesc: 'Specifies the upstream 1D (or 2D) CFD simulation model in the active workspace providing the shock wave profile',
        detailedDesc: 'Selects the exact upstream CFD simulation model whose converged blast wave data (including shock front, expansion wave, and detonation products) will be mapped onto the receiving mesh. Enables seamless multi-stage workflow from fast 1D spherical/planar run into 2D or 3D Cartesian domains.'
    },
    'target_solver': {
        key: 'target_solver',
        label: 'Target Receiving CFD Solver',
        category: 'Remapping Pipeline',
        shortDesc: 'Downstream CFD solver within this model that receives the interpolated shock state',
        detailedDesc: 'Selects the recipient Eulerian CFD solver (CFDSolver3D or CFDSolver2D) onto whose grid the multi-material blast state is interpolated.'
    },
    'remap_radius': {
        key: 'remap_radius',
        label: 'Remap Radial Cutoff (R_remap)',
        unit: 'm',
        category: 'Remapping Pipeline',
        shortDesc: 'Maximum spherical/radial cutoff distance to interpolate (0 = Full Upstream Domain)',
        detailedDesc: 'Radial distance (m) from the burst origin within which conserved mass, momentum, energy, and multi-material phase fractions are mapped onto the receiving 2D/3D mesh via subgrid quadrature. Cells outside R_remap remain at exact quiescent ambient conditions. Set to 0.0 m to remap the entire upstream computational domain.'
    },
    'trigger_type': {
        key: 'trigger_type',
        label: 'VTK Snapshot Trigger Mode',
        category: 'VTK Output',
        shortDesc: 'Snapshot cadence mode: Step Interval or Time Interval',
        detailedDesc: 'Selects whether disk VTK/HDF5 output snapshots are written at fixed hydrodynamic cycle intervals (Step Interval) or fixed physical simulation time intervals (Time Interval).',
        allowedValues: ['Step Interval', 'Time Interval'],
        defaultVal: 'Step Interval'
    },

    // --- CAD & Solid Boundary Obstacles ---
    'stl_file': {
        key: 'stl_file',
        label: 'STL Mesh Filepath',
        category: 'Boundary Geometry',
        shortDesc: 'Path to 3D triangular surface mesh (.stl)',
        detailedDesc: 'Absolute or relative filepath to binary/ASCII STL geometry for solid obstacle Immersed Boundary Method (IBM) rasterization. When saving a model, external STL files are automatically copied alongside the model and updated to portable local relative references (e.g. ./mesh.stl).'
    },
    'k_file': {
        key: 'k_file',
        label: 'LS-DYNA Keyword Filepath',
        category: 'Structural Mechanics',
        shortDesc: 'Path to LS-DYNA Keyword file (*.k / *.key)',
        detailedDesc: 'Filepath to LS-DYNA input deck containing *NODE, *ELEMENT_SOLID, *SECTION, and *MAT keywords for 3D FEM structural simulation. When saving a model, external LS-DYNA decks are automatically copied alongside the model and updated to portable local relative references (e.g. ./structure.k).'
    },
    'fem_setup': {
        key: 'fem_setup',
        label: 'FEM Assembly Preprocessor Configuration',
        category: 'Structural Mechanics',
        shortDesc: 'Assembly configuration for components, sets, materials, and boundary conditions',
        detailedDesc: 'Structured JSON schema encoding parts, element section types, node/part sets, material assignments, Single Point Constraints (SPCs), prescribed velocities, and contact interfaces configured via the interactive 3D FEM Preprocessor modal.'
    },
    'geometry_hash': {
        key: 'geometry_hash',
        label: 'Geometry Signature Hash',
        category: 'Boundary Geometry',
        shortDesc: 'Unique cache key for rasterized mask',
        detailedDesc: 'Cryptographic hash identifying the voxelized geometry mask to avoid redundant GPU voxelization across runs.'
    },
    'voxelization_method': {
        key: 'voxelization_method',
        label: 'Voxelization Algorithm',
        category: 'Boundary Geometry',
        shortDesc: 'Algorithm for rasterizing 3D solid triangles into grid or MPM particles',
        detailedDesc: 'watertight_floodfill (fastest, seed-point raycast + 3D flood fill for closed manifolds), watertight_raycast (hardened Jordan parity raycasting with edge deduplication & leak clamping), thin_shell (surface shell triangles only without interior fill), or winding_number (hierarchical solid angle evaluation for open/dirty CAD meshes; available for both Eulerian CFD and MPM solid particles).'
    },
    'origin_mode': {
        key: 'origin_mode',
        label: 'Transform Origin Reference',
        category: 'Boundary Geometry',
        shortDesc: 'Coordinate origin anchor point for scaling, rotation, and assembly alignment',
        detailedDesc: 'Specifies the spatial coordinate reference point for geometry scaling, rotation, and positioning: "CAD Origin" (default & recommended for assemblies) anchors transforms at the imported CAD (0, 0, 0) file coordinates, scaling and rotating about that origin so multiple STLs exported from a shared assembly maintain perfect relative positioning and scale uniformly into the model domain; "Center" shifts the geometry anchor to its local bounding box centroid before scaling and rotation, placing its centroid at (pos_x, pos_y, pos_z).'
    },
    'scale_x': {
        key: 'scale_x',
        label: 'Scale Factor X (S_x)',
        unit: '×',
        category: 'Boundary Geometry',
        shortDesc: 'Geometric scaling factor along X-axis',
        detailedDesc: 'Dimensionless scaling multiplier applied to the geometry coordinates along the Cartesian X-axis (e.g. 0.001 to convert millimeters to meters, 0.0254 for inches to meters).'
    },
    'scale_y': {
        key: 'scale_y',
        label: 'Scale Factor Y (S_y)',
        unit: '×',
        category: 'Boundary Geometry',
        shortDesc: 'Geometric scaling factor along Y-axis',
        detailedDesc: 'Dimensionless scaling multiplier applied to the geometry coordinates along the Cartesian Y-axis.'
    },
    'scale_z': {
        key: 'scale_z',
        label: 'Scale Factor Z (S_z)',
        unit: '×',
        category: 'Boundary Geometry',
        shortDesc: 'Geometric scaling factor along Z-axis',
        detailedDesc: 'Dimensionless scaling multiplier applied to the geometry coordinates along the Cartesian Z-axis.'
    },
    'rot_x': {
        key: 'rot_x',
        label: 'Rotation X (Euler Roll)',
        unit: 'deg',
        category: 'Boundary Geometry',
        shortDesc: 'Euler rotation angle around X-axis',
        detailedDesc: 'Counter-clockwise rotation angle in degrees around the local X-axis.'
    },
    'rot_y': {
        key: 'rot_y',
        label: 'Rotation Y (Euler Pitch)',
        unit: 'deg',
        category: 'Boundary Geometry',
        shortDesc: 'Euler rotation angle around Y-axis',
        detailedDesc: 'Counter-clockwise rotation angle in degrees around the local Y-axis.'
    },
    'rot_z': {
        key: 'rot_z',
        label: 'Rotation Z (Euler Yaw)',
        unit: 'deg',
        category: 'Boundary Geometry',
        shortDesc: 'Euler rotation angle around Z-axis',
        detailedDesc: 'Counter-clockwise rotation angle in degrees around the local Z-axis.'
    },
    'clip_z_min': {
        key: 'clip_z_min',
        label: 'Z-Axis Clipping Floor',
        unit: 'm',
        category: 'Boundary Geometry',
        shortDesc: 'Minimum vertical coordinate for particle generation',
        detailedDesc: 'Restricts particle seeding to coordinates with z ≥ clip_z_min. Particles generated below this plane (such as a nearfield water sleeve plunging below the seabed mudline) are omitted during initialization.'
    },
    'clip_z_max': {
        key: 'clip_z_max',
        label: 'Z-Axis Clipping Ceiling',
        unit: 'm',
        category: 'Boundary Geometry',
        shortDesc: 'Maximum vertical coordinate for particle generation',
        detailedDesc: 'Restricts particle seeding to coordinates with z ≤ clip_z_max. Particles generated above this plane (such as a nearfield water sleeve expanding above the ocean free surface) are omitted during initialization.'
    },

    // --- MPM Continuum Particle Dynamics ---
    'transfer_scheme': {
        key: 'transfer_scheme',
        label: 'MPM Transfer Kernel',
        category: 'MPM Particle Mechanics',
        shortDesc: 'Particle-grid interpolation shape function (Object > Material > Domain)',
        detailedDesc: 'Precedence: Object > Material > Domain > Solver Default (BSpline). Set to Default on a Material or Object to inherit the MPM Domain scheme; any explicit selection overrides the domain and is always honoured by the solver (logged at init as [MPM-SCHEME]). Options: Radial MLS (isotropic Wendland C2 kernel, zero grid-crossing noise), BSpline (quadratic B-splines), Cubic BSpline (cubic C2 B-splines), GIMP (Generalized Interpolation Material Point), Standard (linear hat functions), or Default (inherit).'
    },
    'particle_distribution': {
        key: 'particle_distribution',
        label: 'Particle Seeding Lattice Pattern',
        category: 'MPM Particle Discretization',
        shortDesc: 'Geometric arrangement of initial particle centroids (Object > Domain)',
        detailedDesc: 'Controls initial material point placement and Voronoi quadrature weighting (Precedence: Object > Domain > Solver Default Cartesian). Set to Default on MPMObject3D/2D to inherit the MPM Domain setting; any explicit selection overrides the domain for that object. Options: Cartesian (orthogonal sub-cell lattice; fastest, exact uniform quadrature, but aligned with background grid axes), Hexagonal (staggered close-packed lattice), Jittered (bounded ±0.35 sub-cell stratified random seed with 1-pass Voronoi centroid relaxation and geometry-clipped sub-voxel Voronoi volume/GIMP-domain weighting; breaks collinear particle planes while maintaining <1% P2G nodal volume CV), or BlueNoise (stratified phase-dispersed seed on a periodic torus followed by 2-stage medium/short-range isotropic repulsive relaxation and geometry-clipped sub-voxel Voronoi volume/centroid quadrature; achieves <0.5% P2G nodal volume CV, smooth continuum bulging on homogeneous armor, and zero axis-aligned fracture paths).'
    },
    'boundary_filling': {
        key: 'boundary_filling',
        label: 'Curved Boundary Discretization Mode',
        category: 'MPM Particle Discretization',
        shortDesc: 'Volume fractioning and centroid alignment on curved boundaries (Object > Domain)',
        detailedDesc: 'Precedence: Object > Domain > Solver Default (Stairstepped). Set to Default on MPMObject3D/2D to inherit the MPM Domain setting; any explicit selection overrides the domain for that object. Options: Stairstepped (binary inside/outside voxelization) or Partial (sub-voxel cut-cell integration with centroid alignment; guarantees exact analytical volume and mass conservation on curved primitives).'
    },
    'velocity_scheme': {
        key: 'velocity_scheme',
        label: 'MPM Velocity Scheme',
        category: 'MPM Particle Mechanics',
        shortDesc: 'Particle velocity update algorithm',
        detailedDesc: 'APIC (Affine Particle-in-Cell - preserves angular momentum and vorticity with zero artificial dissipation; recommended default), PIC (Particle-in-Cell - highly dissipative), or FLIP (Fluid-Implicit-Particle - zero dissipation, blended with APIC).'
    },
    'flip_blend': {
        key: 'flip_blend',
        label: 'FLIP / APIC Blending Ratio',
        unit: '%',
        category: 'MPM Particle Mechanics',
        shortDesc: 'Fraction of FLIP velocity vs APIC velocity',
        detailedDesc: 'Blending coefficient (0.0 to 1.0) between FLIP and APIC/PIC momentum updates. 0.95 = 95% FLIP (energy conserving) + 5% APIC (noise damping).'
    },
    'smooth_plastic_strain': {
        key: 'smooth_plastic_strain',
        label: 'Plastic Strain Spatial Smoothing',
        category: 'MPM Particle Mechanics',
        shortDesc: 'Per-material / domain integral-conserving nonlocal plastic strain smoothing',
        detailedDesc: 'Applies mass-weighted spherical Gaussian smoothing (R = max(nonlocal_radius, 1.25 × dx)) to intact-particle equivalent plastic strain on the background grid, driving integral-conserving nonlocal damage increments to prevent 1-cell Cartesian grid locking. Already-failed particles (D >= 0.99) are excluded so loose debris never bleeds damage into intact fragment edges. On Material nodes, select Default to inherit the domain setting, Enabled for thick target plates, or Disabled for thin jackets requiring razor-sharp local fracture.'
    },
    'enable_crack_splitting': {
        key: 'enable_crack_splitting',
        label: 'Damage-Field Crack Splitting (DFGS)',
        category: 'MPM Particle Mechanics',
        shortDesc: 'Splits cracked grid nodes into two local velocity fields (Homel & Herbold 2017) for sharp, zero-thickness 3D fracture edges',
        detailedDesc: 'Enables Damage-Field Gradient Splitting (DFGS) on cracked single-material solid grid nodes (D_max >= 0.70). Computes the 26-point isotropic damage gradient and 3×3 structure tensor to extract the local crack plane normal n_I and ridge centroid x_D_I, splitting particles on opposite sides of the crack into two independent velocity fields (v_+, v_-). Opening mode smoothly transitions from cohesive bonding to free separation across D ∈ [0.70, 0.99]; closing mode enforces exact conservative Bardenhagen non-penetration and Coulomb friction (m_+ v_+ + m_- v_- == m_tot v_cm). Eliminates cross-crack numerical glue and APIC velocity-gradient bleed for crisp, discrete fragment edges. On Material nodes, select Default to inherit the MPMDomain3D setting, Enabled to opt-in brittle/hard fracturing materials, or Disabled to opt-out ductile/granular layers.'
    },
    'mpm_formulation': {
        key: 'mpm_formulation',
        label: 'MPM Formulation (ULMPM / TLMPM)',
        category: 'MPM Particle Mechanics',
        allowedValues: ['Default', 'Updated Lagrangian (ULMPM)', 'Total Lagrangian (TLMPM)'],
        shortDesc: 'Selects Updated Lagrangian (ULMPM) or Total Lagrangian (TLMPM) reference-space kinematics for solid bodies',
        detailedDesc: 'Controls whether solid bodies integrate internal forces on the spatial Eulerian grid (Updated Lagrangian MPM, ULMPM) or on a dedicated per-body reference-space grid (Total Lagrangian MPM, TLMPM, de Vaucorbeil et al. 2020) using First Piola-Kirchhoff stress P = σ · cof(F) and exact deformation gradient F^{n+1} = F^n + Δt · F_dot. TLMPM completely eliminates ULMPM tensile instability, numerical clumping/blobbing, and cell-crossing noise in thin stretching ductile sheets (e.g. copper bullet jackets, aluminum skins, steel liners), while preserving full dual-grid Bardenhagen multi-velocity contact with both TLMPM and ULMPM bodies. Failed or severely inverted particles (D >= 0.99, J < 0.25, or J > 4.0) cleanly sever from the reference grid and automatically hand off to ULMPM debris transport. Fluids, explosives, and soils remain ULMPM automatically. On Material nodes, select Default to inherit MPMDomain3D, or override per-material to run mixed TLMPM + ULMPM simulations.'
    },
    'contact_method': {
        key: 'contact_method',
        label: 'Contact Formulation & Method',
        category: 'MPM Particle Mechanics',
        shortDesc: 'Selects the multi-body contact algorithm for inter-material and inter-body interactions',
        detailedDesc: 'Governs how interacting bodies and materials are handled: (1) Single-Velocity (Standard MPM): All particles share a single lumped velocity field at each grid node; touching bodies naturally stick/weld together with continuous velocity. (2) Discrete Element (DEM): Pairwise kinematic impulse contact between Lagrangian particles to prevent high-speed debris and gaseous detonation products from tunneling through solid structures. (3) Multi-Velocity (Bardenhagen): Formulates distinct velocity and momentum fields per material/part group on the background grid (Bardenhagen et al. 2000/2001). Resolves normal non-penetration and tangential Coulomb friction at interface nodes where multiple velocity fields overlap, while allowing natural separation and rebound without numerical sticking.'
    },
    'bardenhagen_grouping_policy': {
        key: 'bardenhagen_grouping_policy',
        label: 'Uncoupled Part Grouping Policy',
        category: 'MPM Particle Mechanics',
        shortDesc: 'Determines how uncoupled MPM parts are assigned to Bardenhagen velocity fields by default',
        detailedDesc: 'Controls the default velocity field partitioning when Multi-Velocity (Bardenhagen) contact is active: (1) Per-Object Independent (Default): Every uncoupled MPMObject3D part receives its own distinct velocity field, ensuring two separate parts made of the same material (e.g., two steel plates) still collide and separate via Bardenhagen contact unless explicitly bonded via an MPMContactCoupler3D node or shared Velocity Group tag. (2) By Material Node: Parts sharing the same Material node share a single velocity field unless overridden.',
        allowedValues: ['Per-Object Independent', 'By Material Node'],
        defaultVal: 'Per-Object Independent',
        solverScope: 'MPM'
    },
    'bardenhagen_initial_tie': {
        key: 'bardenhagen_initial_tie',
        label: 'Initial-Contact Tie (Contact Initialisation)',
        category: 'MPM Particle Mechanics',
        shortDesc: 'Ties velocity fields of bodies that are touching and rigid-body co-moving at t = 0 so Bardenhagen contact does not act on their initial interface',
        detailedDesc: 'At initialisation the solver searches for pairs of Bardenhagen velocity fields whose particles touch (centre distance below 1.25 x the mean particle spacing h = cbrt(V0)) and whose touching particle pairs are all rigid-body co-moving to round-off (v_a + B_a (x_b - x_a) = v_b, translation plus spin). Ties are closed transitively (Nose - Cap - Body form one cluster). At every grid node carrying tied fields the fields are merged into one contact body (member velocity = cluster momentum / cluster mass, exact momentum conservation) and Bardenhagen contact acts only between clusters. A tied pair is released when it separates along the interface normal n = unit(g_a - g_b) faster than 1e5 x FLT_EPS x max(|v_a|, |v_b|), so genuinely separating bodies (fragments, spall) detach. Rationale: conformal sub-cell interfaces (e.g. a 1.6 mm cap jacket on a 7-10 mm grid) have noisy mass-gradient normals; running contact there with spin produced spurious plastic strain. Side effect: sliding friction between initially touching co-moving bodies is lost while they remain pressed together (equivalent to an automatic bond). Bodies that approach each other are never tied. Disable to recover plain Bardenhagen contact at all interfaces.',
        allowedValues: ['Disabled', 'Enabled'],
        defaultVal: 'Enabled',
        solverScope: 'MPM'
    },
    'velocity_group': {
        key: 'velocity_group',
        label: 'Velocity Field / Bonded Group',
        category: 'MPM Particle Mechanics',
        shortDesc: 'Assigns this MPM part to an independent Bardenhagen velocity field or a bonded Single-Velocity group',
        detailedDesc: 'Specifies the velocity field partition for this MPMObject3D when Multi-Velocity (Bardenhagen) contact is enabled on the domain. Setting to "Independent (Auto)" gives this part its own separable Bardenhagen velocity field (unless wired to an MPMContactCoupler3D node). Assigning multiple parts to the same group (e.g. "Bonded Group A", "Bonded Group B", etc.) merges them into a shared Single-Velocity continuum field so they remain monolithically bonded at their interface while interacting with all other parts/groups via Bardenhagen multi-velocity contact.',
        allowedValues: ['Independent (Auto)', 'Bonded Group A', 'Bonded Group B', 'Bonded Group C', 'Bonded Group D', 'Bonded Group E', 'Bonded Group F'],
        defaultVal: 'Independent (Auto)',
        solverScope: 'MPM'
    },
    'coupler_mode': {
        key: 'coupler_mode',
        label: 'Coupler Kinematics Mode',
        category: 'MPM Particle Mechanics',
        shortDesc: 'Selects whether coupled MPM parts share a bonded Single-Velocity field or remain Independent',
        detailedDesc: 'Governs how the MPMObject3D parts wired to this MPMContactCoupler3D node interact: (1) Bonded (Single-Velocity): All connected parts are mapped to a single shared velocity field on the background grid while preserving each part\'s individual constitutive material model (e.g. Steel liner bonded to Concrete wall, or Explosive charge bonded to Metal casing). Zero internal contact overhead is incurred between the bonded parts, while the composite assembly interacts with all external parts via Bardenhagen Multi-Velocity contact. (2) Independent (Bardenhagen): Connected parts retain separate velocity fields.',
        allowedValues: ['Bonded (Single-Velocity)', 'Independent (Bardenhagen)'],
        defaultVal: 'Bonded (Single-Velocity)',
        solverScope: 'MPM'
    },
    'coupler_group_tag': {
        key: 'coupler_group_tag',
        label: 'Bonded Group Identifier',
        category: 'MPM Particle Mechanics',
        shortDesc: 'Group tag shared by parts wired to this Bardenhagen contact coupler',
        detailedDesc: 'Identifier linking this MPMContactCoupler3D node with the per-part velocity_group tag. Parts wired to this coupler or assigned to the matching Bonded Group tag share the same Single-Velocity grid field.',
        allowedValues: ['Bonded Group A', 'Bonded Group B', 'Bonded Group C', 'Bonded Group D', 'Bonded Group E', 'Bonded Group F'],
        defaultVal: 'Bonded Group A',
        solverScope: 'MPM'
    },
    'enable_impact_welding': {
        key: 'enable_impact_welding',
        label: 'Thermo-Mechanical Impact Welding',
        category: 'MPM Particle Mechanics',
        shortDesc: 'Enables metallurgical fusion bonding and thermal sintering across high-velocity multi-material interfaces',
        detailedDesc: 'Enables thermo-mechanical cohesive fusion bonding during Multi-Velocity (Bardenhagen) contact and solid-state thermal sintering across both CPU and GPU backends. When contacting materials reach elevated homologous temperature (T* = (T - T_room) / (T_melt - T_room) >= 0.45) or intense interfacial plastic shear strain (eps_p >= 0.25), a smooth thermo-mechanical weld factor alpha_weld in [0, 1] locks separating and tangential velocities toward the shared center-of-mass velocity v_cm while conserving exact linear momentum. Additionally enables solid-state sintering healing when compressed particles exceed 0.75 * T_melt, restoring damaged/spalled interface zones.'
    },
    'enable_frictional_heating': {
        key: 'enable_frictional_heating',
        label: 'Interfacial Frictional Heating',
        category: 'MPM Particle Mechanics',
        shortDesc: 'Converts Bardenhagen contact and Coulomb sliding kinetic energy dissipation into interfacial thermal energy',
        detailedDesc: 'Enforces First-Law total energy conservation at multi-velocity contact interfaces by converting kinetic energy dissipated during inelastic normal collision and tangential Coulomb frictional sliding (Delta_K_fric = K_pre - K_post >= 0) directly into specific internal thermal energy (q_fric = Delta_K_fric / m_node). Gathered back to contacting particles during G2P (e_int += q_fric, T = T_room + e_int / Cp), capturing intense localized surface flash heating during oblique high-velocity impact and explosive welding.'
    },
    'enable_thermal_conduction': {
        key: 'enable_thermal_conduction',
        label: 'Grid Thermal Conduction & Quenching',
        category: 'MPM Particle Mechanics',
        shortDesc: 'Enables background grid thermal diffusion so molten/heated interfaces cool and re-solidify into bulk metal',
        detailedDesc: 'Activates explicit Fourier thermal diffusion across the Eulerian background grid during the grid update step. Heat concentrated in thin shock-heated or frictionally melted interface layers (T >= T_melt, where Johnson-Cook thermal softening reduces flow stress toward zero) conducts into the adjacent cold metallic bulk and across dissimilar metal boundaries. As the interface quenches back below T_melt, it recovers solid Johnson-Cook shear strength and locks in a metallurgical bond.'
    },
    'enable_dem_contact': {
        key: 'enable_dem_contact',
        label: 'Particle DEM Contact & Barrier',
        category: 'MPM Particle Mechanics',
        shortDesc: 'Enables Discrete Element Method (DEM) pairwise contact barrier between MPM particles',
        detailedDesc: 'Activates Discrete Element Method (DEM) kinematic impulse contact resolution between Lagrangian MPM material points. Prevents high-speed detonation gas particles and fragmented debris from tunneling through solid structures (steel casings, concrete walls). Conserves linear momentum exactly via pairwise kinematic impulse exchange and Coulomb frictional slip without Hookean penalty springs, avoiding high-frequency chatter or CFL timestep reductions.'
    },
    'dem_friction': {
        key: 'dem_friction',
        label: 'Contact Coulomb Friction (μ)',
        unit: 'ratio [0, 1]',
        category: 'MPM Particle Mechanics',
        shortDesc: 'Coulomb friction coefficient for multi-material grid contact and particle DEM collisions',
        detailedDesc: 'Coulomb friction coefficient (μ in [0, 1]) governing interface shear resistance across overlapping materials on the background grid (Bardenhagen contact) and tangential slip impulse during pairwise particle DEM collisions (J_t <= μ * J_n). Dissipates tangential kinetic energy and prevents unphysical frictionless slipping between debris fragments and structural walls.'
    },
    'dem_restitution': {
        key: 'dem_restitution',
        label: 'Contact Restitution Coefficient',
        unit: 'ratio [0, 1]',
        category: 'MPM Particle Mechanics',
        shortDesc: 'Normal coefficient of restitution for multi-material interface separation and particle collisions',
        detailedDesc: 'Normal coefficient of restitution (e in [0, 1]) governing momentum restitution and kinetic energy dissipation during multi-material grid interface separation and particle DEM collisions: v_rel,post = -e * v_rel,pre. For extreme explosive shock and high-speed metal impact, default 0.0 (fully plastic dissipation) provides maximum numerical stability and prevents artificial kinetic bounce.'
    },
    'dem_contact_scale': {
        key: 'dem_contact_scale',
        label: 'DEM Contact Radius Multiplier',
        unit: 'multiplier',
        category: 'MPM Particle Mechanics',
        shortDesc: 'Geometric multiplier on particle contact sphere radius',
        detailedDesc: 'Scaling factor applied to the effective sphere radius of material points (R_contact = scale * 0.5 * (V_p)^(1/3)). Values near 1.0 match the physical continuum particle volume. The stabilized DEM kernel employs in-register relative velocity updates, physical impulse bounds, and APIC affine tensor relaxation to guarantee strict energy dissipation and numerical stability even at elevated multipliers (scale = 1.25 to 1.50+), creating an impenetrable protective barrier against high-velocity particle tunneling without numerical explosions.'
    },
    'dem_contact_mode': {
        key: 'dem_contact_mode',
        label: 'DEM Contact Interaction Mode',
        unit: 'discrete mode',
        category: 'MPM Particle Mechanics',
        shortDesc: 'Selective pairwise filtering mode governing which material categories participate in DEM contact',
        detailedDesc: 'Selects the multi-body contact filtering strategy to protect continuum mechanics while preventing unphysical interpenetration across diverse physics regimes: (1) Gas-Solid Only (Default): Enforces non-penetration strictly between reacted detonation gas products (lambda > 0.5) and solid structures; unreacted explosive and solid-solid interfaces remain 100% governed by the continuum grid without initial boundary shocks. (2) Ballistic Impacts & Gas: Evaluates both reacted gas-solid contact and high-velocity solid-solid inter-object impacts (projectiles, shrapnel, soil ejecta, armor plate impact). (3) All Dynamic Contacts: Evaluates all inter-object particle pairs meeting the relative approach velocity threshold.'
    },
    'dem_velocity_threshold': {
        key: 'dem_velocity_threshold',
        label: 'DEM Approach Velocity Gate',
        unit: 'm/s',
        category: 'MPM Particle Mechanics',
        shortDesc: 'Minimum relative normal closing velocity required to activate kinematic contact impulse',
        detailedDesc: 'Minimum normal approach velocity (|v_n| = -(v_rel · n) >= v_thresh, default 1.0 m/s) required to activate DEM repulsion between particles. Touching CAD interfaces and bodies at rest (v_rel = 0 at t = 0) or separating particles experience identically zero DEM impulse, eliminating artificial pre-detonation shockwaves, pre-shattering, or distortion of explosive charges prior to detonation.'
    },
    'ppc': {
        key: 'ppc',
        label: 'Particles Per Cell (PPC)',
        unit: 'particles',
        category: 'Discretization & Seeding',
        shortDesc: 'Lagrangian particle sampling density per Eulerian grid cell (0 = Inherit Domain on MPMObject)',
        detailedDesc: 'Number of discrete Lagrangian particles initialized per Eulerian background cell (Precedence: Object > Domain > Solver Default). On MPMObject2D/MPMObject3D, set to 0 (Default) to inherit the MPM Domain PPC, or specify a positive integer (>= 1) to override for that individual object. On MPMDomain3D (default 8) / MPMDomain2D (default 4), sets the solver-wide default. On Charge3D (default 64), controls high-density gas tracer sampling for expanding detonation products.'
    },
    'shape_type': {
        key: 'shape_type',
        label: 'Structural Shape Type',
        category: 'Structural Mechanics',
        shortDesc: 'Geometry primitive for solid body',
        detailedDesc: 'Selects the primitive geometric shape (Box, Cylinder, Sphere, STL Surface, Rectangle, Circle) for structural discretization.'
    },
    'pos_x': {
        key: 'pos_x',
        label: 'Centroid X Position',
        unit: 'm',
        category: 'Structural Mechanics',
        shortDesc: 'Initial X-coordinate of solid object centroid',
        detailedDesc: 'Spatial X-coordinate (m) of structural body centroid.'
    },
    'pos_y': {
        key: 'pos_y',
        label: 'Centroid Y Position',
        unit: 'm',
        category: 'Structural Mechanics',
        shortDesc: 'Initial Y-coordinate of solid object centroid',
        detailedDesc: 'Spatial Y-coordinate (m) of structural body centroid.'
    },
    'pos_z': {
        key: 'pos_z',
        label: 'Centroid Z Position',
        unit: 'm',
        category: 'Structural Mechanics',
        shortDesc: 'Initial Z-coordinate of solid object centroid',
        detailedDesc: 'Spatial Z-coordinate (m) of structural body centroid.'
    },
    'size_x': {
        key: 'size_x',
        label: 'Dimension X (Size_X)',
        unit: 'm',
        category: 'Structural Mechanics',
        shortDesc: 'Solid box length along X',
        detailedDesc: 'Total physical width of structural box along X-axis in meters.'
    },
    'size_y': {
        key: 'size_y',
        label: 'Dimension Y (Size_Y)',
        unit: 'm',
        category: 'Structural Mechanics',
        shortDesc: 'Solid box length along Y',
        detailedDesc: 'Total physical height of structural box along Y-axis in meters.'
    },
    'size_z': {
        key: 'size_z',
        label: 'Dimension Z (Size_Z)',
        unit: 'm',
        category: 'Structural Mechanics',
        shortDesc: 'Solid box length along Z',
        detailedDesc: 'Total physical depth of structural box along Z-axis in meters.'
    },
    'radius': {
        key: 'radius',
        label: 'Outer Radius (R_out)',
        unit: 'm',
        category: 'Structural Mechanics',
        shortDesc: 'Outer radius of cylinder or sphere',
        detailedDesc: 'Outer physical radius (m) of structural cylinder or sphere.'
    },
    'inner_radius': {
        key: 'inner_radius',
        label: 'Inner Radius (R_in)',
        unit: 'm',
        category: 'Structural Mechanics',
        shortDesc: 'Inner bore radius for hollow tubes/cylinders',
        detailedDesc: 'Internal bore radius (m) for hollow pipe, tube, or ring geometries (0.0 = solid cylinder).'
    },
    'height': {
        key: 'height',
        label: 'Height / Length (H)',
        unit: 'm',
        category: 'Structural Mechanics',
        shortDesc: 'Total height of structural cylinder',
        detailedDesc: 'Total physical length/height (m) of cylindrical solid body along its principal axis.'
    },
    'vel_x': {
        key: 'vel_x',
        label: 'Initial Velocity X (V_x)',
        unit: 'm/s',
        category: 'Structural Mechanics',
        shortDesc: 'Initial translational velocity along X',
        detailedDesc: 'Initial linear velocity component (m/s) along Cartesian X-axis.'
    },
    'vel_y': {
        key: 'vel_y',
        label: 'Initial Velocity Y (V_y)',
        unit: 'm/s',
        category: 'Structural Mechanics',
        shortDesc: 'Initial translational velocity along Y',
        detailedDesc: 'Initial linear velocity component (m/s) along Cartesian Y-axis.'
    },
    'vel_z': {
        key: 'vel_z',
        label: 'Initial Velocity Z (V_z)',
        unit: 'm/s',
        category: 'Structural Mechanics',
        shortDesc: 'Initial translational velocity along Z',
        detailedDesc: 'Initial linear velocity component (m/s) along Cartesian Z-axis.'
    },
    'angular_vel': {
        key: 'angular_vel',
        label: 'Angular Velocity (ω)',
        unit: 'rad/s',
        category: 'Structural Mechanics',
        shortDesc: 'Initial rotational angular speed',
        detailedDesc: 'Initial angular velocity (rad/s) about the center of mass in 2D.'
    },
    'angular_vel_x': {
        key: 'angular_vel_x',
        label: 'Angular Velocity X (ω_x)',
        unit: 'rad/s',
        category: 'Structural Mechanics',
        shortDesc: 'Initial angular spin around X-axis',
        detailedDesc: 'Initial rotational velocity (rad/s) about the centroid X-axis.'
    },
    'angular_vel_y': {
        key: 'angular_vel_y',
        label: 'Angular Velocity Y (ω_y)',
        unit: 'rad/s',
        category: 'Structural Mechanics',
        shortDesc: 'Initial angular spin around Y-axis',
        detailedDesc: 'Initial rotational velocity (rad/s) about the centroid Y-axis.'
    },
    'angular_vel_z': {
        key: 'angular_vel_z',
        label: 'Angular Velocity Z (ω_z)',
        unit: 'rad/s',
        category: 'Structural Mechanics',
        shortDesc: 'Initial angular spin around Z-axis',
        detailedDesc: 'Initial rotational velocity (rad/s) about the centroid Z-axis.'
    },

    // --- Solid Constitutive Models & Materials ---
    'material_model': {
        key: 'material_model',
        label: 'Constitutive Model & Formulation',
        category: 'Material Constitutive',
        shortDesc: 'Universal constitutive formulation or thermodynamic EOS model',
        detailedDesc: 'Selects the constitutive formulation or thermodynamic EOS: Linear Elastic, Hypoelastic (von Mises J2 plasticity), Johnson-Cook + Mie-Grüneisen (viscoplasticity + shock Hugoniot), Concrete Damage (RHT, K&C, CSCM), CREST Reactive Burn (hot-spot SDT), Ideal Gas (ambient atmospheric air), Ideal Gas Charge (simplified gamma-law blast source), or JWL Detonation Gas (Jones-Wilkins-Lee explosive expansion EOS).'
    },
    'preset': {
        key: 'preset',
        label: 'Material Property Preset',
        category: 'Material Constitutive',
        shortDesc: 'Pre-calibrated empirical parameters from literature for the selected model',
        detailedDesc: 'Loads peer-reviewed, laboratory-calibrated material properties dynamically filtered for the active constitutive formulation: structural & armor steels (A36, S275, S355, S460, 1006, 1020, AISI 4150, AISI 4340 and heat-treated variants [Penetrator Nose 55-58 HRC, Shell Base 32-36 HRC, Annealed, Normalized, Q&T 315-650°C], Krupp E22, US Class 4 RHA [WWII AXS-488 / 240 HB], HY-80, HY-100, RHA [MIL-A-12560], AR550 [NIJ Level III+ 550 HBW, As-Quenched 570 HBW, Tempered 300°C 500 HBW], Armox, Weldox, stainless steels, Tool Steel D2, AP M2 Core Steel [AISI 4063/4068, 62 HRC / 610-650 HB], AISI 52100 Bearing Steel [62 HRC]), light alloys, concrete/masonry grades, soils & geomaterials (marine clay, silty clay, saturated mud/slurry, sand, granite, basalt, sandstone, limestone, shale, ice), soft materials & bio-surrogates (10% & 20% ballistic gelatins, hydrodynamic water, silicone tissue simulant, hydrogel), polymers, ceramics, unreacted explosive solids, CFD ideal gases, and JWL detonation products (or Custom).'
    },
    'base_preset': {
        key: 'base_preset',
        label: 'Base Material Preset',
        category: 'Material Constitutive',
        shortDesc: 'Origin preset ID retained when material parameters are customized',
        detailedDesc: 'Stores the calibrated preset name that a modified Material node was originally derived from, enabling non-standard parameter diffing, provenance badges, and 1-click revert. Cleared when explicitly detached to standalone Custom.'
    },
    'solid_model': {
        key: 'solid_model',
        label: 'Pillar 1: Solid Reactant EOS',
        unit: 'model',
        category: 'Energetic Material Architecture',
        shortDesc: 'Unreacted solid reactant equation of state formulation',
        detailedDesc: 'Thermodynamic equation of state governing unreacted solid explosive before initiation: Mie-Grüneisen Shock Reactant (Rankine-Hugoniot shock velocity Us = c0 + s*up with Grüneisen gamma) or Davis Solid Reactant (Davis-Fickett complete reactant EOS with temperature and specific heat).',
        allowedValues: ['Mie-Grüneisen Shock Reactant', 'Davis Solid Reactant', 'Unreacted JWL (Lee-Tarver)'],
        defaultVal: 'Mie-Grüneisen Shock Reactant',
        solverScope: 'MPM+FV'
    },
    'burn_model': {
        key: 'burn_model',
        label: 'Pillar 2: Reaction Kinetics',
        unit: 'model',
        category: 'Energetic Material Architecture',
        shortDesc: 'Detonation reaction progress rate law and kinetics formulation',
        detailedDesc: 'Chemical reaction rate law governing explosive progress fraction lambda: Programmed Wavefront Burn (Huygens geometric raycast wavefront smearing), Lee-Tarver 3-Stage ODE (ignition at hot-spots, intermediate laminar burn growth, and rapid completion), or CREST Shock Entropy Kinetics (entropy- and shock-filtered hot-spot nucleation).',
        allowedValues: ['Programmed Wavefront Burn', 'Lee-Tarver 3-Stage ODE', 'CREST Shock Entropy Kinetics'],
        defaultVal: 'Programmed Wavefront Burn',
        solverScope: 'MPM+FV'
    },
    'product_model': {
        key: 'product_model',
        label: 'Pillar 3: Detonation Products EOS',
        unit: 'model',
        category: 'Energetic Material Architecture',
        shortDesc: 'Reacted explosive detonation product gas equation of state',
        detailedDesc: 'Thermodynamic expansion equation of state for reacted detonation product gases: JWL Product Gas (Jones-Wilkins-Lee high-pressure expansion EOS with dual exponential terms) or Davis Detonation Product (Davis-Fickett product gas EOS with variable adiabatic gamma).',
        allowedValues: ['JWL Product Gas', 'Davis Detonation Product'],
        defaultVal: 'JWL Product Gas',
        solverScope: 'MPM+FV'
    },
    'density': {
        key: 'density',
        label: 'Mass Density (ρ₀)',
        unit: 'kg/m³',
        category: 'Material Constitutive',
        shortDesc: 'Reference mass density',
        detailedDesc: 'Reference initial mass density (kg/m³) of the continuum medium (fluid gas or solid). For Ideal Gas EOS, governed by ρ = p_atm / (R · T_atm). For solid materials, governs inertia, stress wave propagation speeds (c_p, c_s), and dynamic acoustic impedance.'
    },
    'ambient_rho': {
        key: 'ambient_rho',
        label: 'Ambient Gas Density (ρ_amb)',
        unit: 'kg/m³',
        category: 'Atmospheric & Ambient EOS',
        shortDesc: 'Ambient atmospheric gas density',
        detailedDesc: 'Thermodynamic equilibrium mass density (kg/m³) of unperturbed ambient air, calculated via ρ = p_atm / (R · T_atm) with R = 287.058 J/(kg·K).'
    },
    'ambient_p': {
        key: 'ambient_p',
        label: 'Ambient Gas Pressure (p_amb)',
        unit: 'Pa',
        category: 'Atmospheric & Ambient EOS',
        shortDesc: 'Ambient atmospheric static pressure',
        detailedDesc: 'Thermodynamic equilibrium hydrostatic pressure (Pa) of unperturbed ambient air, identical to atmospheric pressure p_atm (101,325 Pa at STP).'
    },
    'ambient_o2_fraction': {
        key: 'ambient_o2_fraction',
        label: 'Ambient O₂ Mass Fraction',
        unit: 'dim',
        category: 'Atmospheric & Ambient EOS',
        shortDesc: 'Oxygen mass fraction of the ambient Eulerian background fluid',
        detailedDesc: 'Fraction of molecular oxygen O2 present in the ambient medium (0.233 for standard atmospheric air, 0.0 for pure nitrogen or noble gases, 1.0 for pure oxygen). Connects directly to the Multi-Material afterburn solver to determine oxidizer availability.'
    },
    'enable_heterogeneity': {
        key: 'enable_heterogeneity',
        label: 'Material Heterogeneity',
        category: 'Material Constitutive',
        shortDesc: 'Enable scale- and mesh-independent spatial Weibull flaw heterogeneity',
        detailedDesc: 'Evaluates an object-local, spatially correlated 3D/2D Weibull random field with physical correlation length l_corr to represent microstructural inclusion/flaw variability. Scales fracture loci (ductile metals) or flaw-governed strength and fracture energy envelopes (ceramics, concrete, rock, foams) without distorting bulk metallic yield stress.'
    },
    'enable_anisotropy': {
        key: 'enable_anisotropy',
        label: 'Transverse Anisotropy',
        category: 'Material Constitutive',
        shortDesc: 'Enable directional strength / stiffness anisotropy',
        detailedDesc: 'Enables transversely isotropic elasticity and directional failure thresholds along a specified material symmetry vector.'
    },
    'anisotropy_ratio': {
        key: 'anisotropy_ratio',
        label: 'Anisotropy Ratio',
        unit: 'dim',
        category: 'Material Constitutive',
        shortDesc: 'Ratio of longitudinal to transverse directional strength',
        detailedDesc: 'Ratio of longitudinal along-axis stiffness/strength to transverse cross-axis properties for laminated composites, geological bedding, or reinforced media.'
    },
    'anisotropy_axis': {
        key: 'anisotropy_axis',
        label: 'Anisotropy Axis',
        category: 'Material Constitutive',
        shortDesc: 'Principal alignment axis for material anisotropy',
        detailedDesc: 'Selects the principal material symmetry vector: X-axis [1,0,0], Y-axis [0,1,0], Z-axis [0,0,1], or Custom user-specified 3D direction vector.'
    },
    'anisotropy_dir_x': {
        key: 'anisotropy_dir_x',
        label: 'Anisotropy Dir X',
        unit: 'dim',
        category: 'Material Constitutive',
        shortDesc: 'X-component of custom anisotropy orientation vector',
        detailedDesc: 'Normalized X-component of the principal material symmetry vector for anisotropic constitutive response.'
    },
    'anisotropy_dir_y': {
        key: 'anisotropy_dir_y',
        label: 'Anisotropy Dir Y',
        unit: 'dim',
        category: 'Material Constitutive',
        shortDesc: 'Y-component of custom anisotropy orientation vector',
        detailedDesc: 'Normalized Y-component of the principal material symmetry vector for anisotropic constitutive response.'
    },
    'anisotropy_dir_z': {
        key: 'anisotropy_dir_z',
        label: 'Anisotropy Dir Z',
        unit: 'dim',
        category: 'Material Constitutive',
        shortDesc: 'Z-component of custom anisotropy orientation vector',
        detailedDesc: 'Normalized Z-component of the principal material symmetry vector for anisotropic constitutive response.'
    },
    'youngs_modulus': {
        key: 'youngs_modulus',
        label: 'Young\'s Modulus (E)',
        unit: 'Pa',
        category: 'Material Constitutive',
        shortDesc: 'Linear elastic tensile stiffness',
        detailedDesc: 'Elastic modulus E (Pa / GPa) relating uniaxial stress to uniaxial strain in the linear elastic regime before yielding.'
    },
    'poissons_ratio': {
        key: 'poissons_ratio',
        label: 'Poisson\'s Ratio (ν)',
        unit: 'dim',
        category: 'Material Constitutive',
        shortDesc: 'Transverse contraction to axial strain ratio',
        detailedDesc: 'Dimensionless ratio nu of lateral contraction to longitudinal extension. Establishes shear modulus G = E / [2(1+nu)] and bulk modulus K = E / [3(1-2nu)].'
    },
    'yield_stress': {
        key: 'yield_stress',
        label: 'Static Yield Strength (σ_y0)',
        unit: 'Pa',
        category: 'Material Constitutive',
        shortDesc: 'Initial von Mises yield stress limit',
        detailedDesc: 'Initial equivalent von Mises yield stress (Pa / MPa) where reversible linear elasticity ends and irreversible plastic deformation begins.'
    },
    'hardening_modulus': {
        key: 'hardening_modulus',
        label: 'Hardening Modulus (H)',
        unit: 'Pa',
        category: 'Material Constitutive',
        shortDesc: 'Linear plastic tangent hardening slope',
        detailedDesc: 'Plastic hardening modulus H (Pa) governing isotropic flow stress evolution: sigma_y = sigma_y0 + H · epsilon_p.'
    },
    'failure_strain': {
        key: 'failure_strain',
        label: 'Failure Strain (Fallback ε_f at σ*=1/3 / Concrete ε_c0)',
        unit: 'dim',
        category: 'Material Failure',
        shortDesc: 'Fallback fracture strain at σ*=1/3 when JC D1=D2=0 (or Hypoelastic); concrete ε_c0 (~0.0035).',
        detailedDesc: 'Metals (Johnson-Cook): used ONLY when Johnson-Cook fracture constants D1 and D2 are both zero (jc_d1 = jc_d2 = 0), where it defines the local true equivalent plastic fracture strain at uniaxial-tension triaxiality σ*=1/3 with smooth Rice-Tracey triaxiality scaling clamp(exp(-1.5·(σ* - 1/3)), 0.15, 4.0). Whenever |jc_d1| > 0 or |jc_d2| > 0, the authoritative Johnson-Cook locus eps_f = (D1 + D2·exp(D3·σ*))·(1 + D4·ln(ε_dot*))·(1 + D5·T*) governs directly with zero hidden rescaling, and failure_strain is hidden in the UI to prevent ambiguity. Concrete (RHT, K&C, CSCM): unconfined peak compressive strain (~0.0035).'
    },
    'tensile_failure_stress': {
        key: 'tensile_failure_stress',
        label: 'Tensile Spall / UTS Limit (σ_spall)',
        unit: 'Pa',
        category: 'Material Failure',
        shortDesc: 'Tensile spall cutoff (augmented by Bishop-Hill-Mott cavitation limit unless Stress Erosion is enabled)',
        detailedDesc: 'Tensile stress limit (Pa). For ductile metals without explicit Stress Erosion enabled, 3D hydrostatic cavitation is bounded below by the Bishop-Hill-Mott spherical void cavitation threshold p_cav = (2/3)·Y0·(1 + ln(2G/Y0)) so quasi-static uniaxial UTS values do not trigger premature elastic cleavage, and spall softening is regularized over fracture energy G_c / h_elem.'
    },
    'erosion_source': {
        key: 'erosion_source',
        label: 'Erosion Policy Source',
        category: 'Material Failure',
        shortDesc: 'Select Material inheritance or per-object erosion override',
        detailedDesc: 'Controls whether this FEM body inherits failure and erosion thresholds from its assigned Material node ("Inherit Material") or applies custom per-object thresholds ("Override Object"). Erosion is never forced globally by FEMDomain3D.'
    },
    'enable_strain_erosion': {
        key: 'enable_strain_erosion',
        label: 'Enable Strain-Based Erosion',
        category: 'Material Failure',
        shortDesc: 'Erode elements exceeding critical erosion strain cutoff',
        detailedDesc: 'Enables deletion/erosion of severely distorted or failed FEM elements once equivalent plastic strain reaches the erosion_strain cutoff (typically 0.10 / 10%) and damage is saturated.'
    },
    'erosion_strain': {
        key: 'erosion_strain',
        label: 'Erosion Strain Cutoff (ε_er)',
        unit: 'dim',
        category: 'Material Failure',
        shortDesc: 'Element erosion/deletion strain cutoff (typically 0.08–0.15)',
        detailedDesc: 'Critical equivalent plastic strain threshold (typically 0.10 / 10%) at which failed elements are permanently removed from computation once damage has saturated. Distinguishes physical material removal from compressive yield microstrain (ε_c0).'
    },
    'enable_stress_erosion': {
        key: 'enable_stress_erosion',
        label: 'Tensile Stress Erosion',
        category: 'Material Failure',
        shortDesc: 'Erode elements exceeding tensile limit',
        detailedDesc: 'Deletes/erodes elements experiencing tensile stress beyond the erosion_stress limit.'
    },
    'erosion_stress': {
        key: 'erosion_stress',
        label: 'Erosion Stress Limit',
        unit: 'Pa',
        category: 'Material Failure',
        shortDesc: 'Critical tensile stress for element deletion',
        detailedDesc: 'Maximum principal tensile stress (Pa) triggering immediate element erosion.'
    },
    'enable_timestep_erosion': {
        key: 'enable_timestep_erosion',
        label: 'Timestep Degradation Erosion',
        category: 'Material Failure',
        shortDesc: 'Erode highly compressed elements causing timestep collapse',
        detailedDesc: 'Protects explicit time integration by deleting severely compressed or crushed elements whose stable CFL timestep Δt drops below timestep_erosion_factor × Δt₀.'
    },
    'timestep_erosion_factor': {
        key: 'timestep_erosion_factor',
        label: 'Timestep Erosion Fraction',
        unit: 'dim',
        category: 'Material Failure',
        shortDesc: 'Timestep reduction threshold factor (e.g. 0.10)',
        detailedDesc: 'Fraction of initial rest-state stable timestep (e.g. 0.10 = 10%) below which an element is permanently eroded (bypassing cohesive node splitting) to prevent explicit timestep collapse.'
    },
    'min_volume_ratio': {
        key: 'min_volume_ratio',
        label: 'Minimum Element Volume Ratio (J_min)',
        unit: 'dim',
        category: 'Material Failure',
        shortDesc: 'Lower Jacobian threshold for extreme compression / inversion protection',
        detailedDesc: 'Minimum allowed relative element volume ratio J = V / V₀ (typically 0.02). Elements compressed or distorted below this ratio unconditionally erode regardless of accumulated damage to prevent negative Jacobians and explicit CFL collapse.'
    },
    'max_volume_ratio': {
        key: 'max_volume_ratio',
        label: 'Maximum Element Volume Ratio (J_max)',
        unit: 'dim',
        category: 'Material Failure',
        shortDesc: 'Upper Jacobian threshold for extreme element expansion / stretch erosion',
        detailedDesc: 'Maximum allowed relative element volume ratio J = V / V₀ (typically 5.0). Applied when material/object erosion criteria are active to remove severely distended elements.'
    },
    'enable_damage_erosion': {
        key: 'enable_damage_erosion',
        label: 'Enable Damage-Based Erosion',
        category: 'Material Failure',
        shortDesc: 'Erode elements once scalar continuum damage exceeds max_damage',
        detailedDesc: 'Enables element deletion whenever the isotropic or tensile continuum damage variable D >= max_damage, independently of ultimate plastic strain.'
    },
    'max_damage': {
        key: 'max_damage',
        label: 'Maximum Damage Threshold (D_max)',
        unit: 'dim',
        category: 'Material Failure',
        shortDesc: 'Critical scalar damage D in [0, 1] triggering damage erosion',
        detailedDesc: 'Dimensionless continuum damage cutoff (typically 1.0) at which damaged FEM elements are eroded when enable_damage_erosion is enabled.'
    },
    'enable_density_erosion': {
        key: 'enable_density_erosion',
        label: 'Low-Density Particle Erosion',
        category: 'Material Failure',
        shortDesc: 'Erode MPM particles expanding below critical density',
        detailedDesc: 'Enables automatic particle erosion when an MPM particle expands to a sparse state where its physical density ρ = m_p / V_p drops below max(erosion_min_density, erosion_min_density_ratio × ρ_0). Ideal for expanding JWL/Davis detonation gas or cavitating fluids.'
    },
    'erosion_min_density': {
        key: 'erosion_min_density',
        label: 'Min Density Cutoff (ρ_min)',
        unit: 'kg/m³',
        category: 'Material Failure',
        shortDesc: 'Absolute minimum physical density before particle erosion',
        detailedDesc: 'Absolute physical density threshold ρ_min (kg/m³) below which an expanding MPM particle is eroded (or conservatively transferred into the Eulerian FV grid when coupled).'
    },
    'erosion_min_density_ratio': {
        key: 'erosion_min_density_ratio',
        label: 'Min Density Ratio (ρ / ρ₀)',
        unit: 'dim',
        category: 'Material Failure',
        shortDesc: 'Relative density ratio cutoff (e.g. 0.05 = 5% of ρ₀, V/V₀ > 20)',
        detailedDesc: 'Dimensionless ratio ρ / ρ_0 (equivalent to inverse relative volume V_0 / V = 1 / J) below which an expanding MPM particle is eroded. For example, 0.05 erodes particles once they expand beyond 20× their initial volume.'
    },
    'erode_to_fv_grid': {
        key: 'erode_to_fv_grid',
        label: 'Inject Eroded Mass into FV Grid',
        category: 'Material Failure',
        shortDesc: 'Conservatively transfer eroded fluid/explosive particles into Eulerian FV cells',
        detailedDesc: 'When coupled to an Eulerian Finite-Volume CFD solver (FSICoupler2D / FSICoupler3D), eroded MPM fluid or detonation product particles are not discarded; instead, their mass, momentum, total energy, and JWL product species mass are conservatively injected into the overlapping FV cell (supporting dual-resolution Sparse MPM + Coarse Dense FV grids).'
    },

    // --- Johnson-Cook & Shock EOS ---
    'jc_A': {
        key: 'jc_A',
        label: 'Johnson-Cook Static Yield (A)',
        unit: 'Pa',
        category: 'Johnson-Cook Viscoplasticity',
        shortDesc: 'Initial static yield strength parameter',
        detailedDesc: 'Parameter A (Pa) in the Johnson-Cook model: sigma = [A + B·eps^n]·[1 + C·ln(eps_dot*)]·[1 - T*^m].'
    },
    'jc_B': {
        key: 'jc_B',
        label: 'Johnson-Cook Strain Hardening (B)',
        unit: 'Pa',
        category: 'Johnson-Cook Viscoplasticity',
        shortDesc: 'Strain hardening coefficient',
        detailedDesc: 'Hardening coefficient B (Pa) scaling plastic strain hardening.'
    },
    'jc_n': {
        key: 'jc_n',
        label: 'Johnson-Cook Hardening Exponent (n)',
        unit: 'dim',
        category: 'Johnson-Cook Viscoplasticity',
        shortDesc: 'Nonlinear strain hardening exponent',
        detailedDesc: 'Dimensionless exponent n governing the curvature of work hardening.'
    },
    'enable_failed_cohesion': {
        key: 'enable_failed_cohesion',
        label: 'Failed-Debris Residual Cohesion',
        category: 'Material Failure',
        shortDesc: 'Crack-band cohesive traction on failed Johnson-Cook particles (default off)',
        detailedDesc: 'Failed (damage = 1) Johnson-Cook particles normally carry zero tension, so fragments shed spray under any relative velocity. When enabled they keep a tensile and shear cohesion that softens linearly in volume ratio J from s0 at J = 1 to zero at failed_bulking_limit. s0 = min(A, 2·G_c / (h·(J_b − 1))) with G_c = cohesive_fracture_energy and h the background cell size, so the energy dissipated per unit crack area equals G_c independently of mesh resolution. Molten particles (T ≥ T_melt) carry no cohesion. Johnson-Cook only; the solver echoes it in the material log.'
    },
    'failed_bulking_limit': {
        key: 'failed_bulking_limit',
        label: 'Failed-Debris Bulking Limit (J_b)',
        unit: 'dim',
        category: 'Material Failure',
        shortDesc: 'Volume ratio J = V/V0 at which failed-debris cohesion reaches zero',
        detailedDesc: 'Dimensionless volume ratio (> 1, default 1.5) beyond which failed fragments are treated as physically separated and carry no cohesion. Larger values keep debris bound longer and dissipate more energy per unit volume, since s0 scales as 1/(J_b − 1) the dissipated energy per crack area stays G_c.'
    },
    'jc_C': {
        key: 'jc_C',
        label: 'Johnson-Cook Strain Rate Sensitivity (C)',
        unit: 'dim',
        category: 'Johnson-Cook Viscoplasticity',
        shortDesc: 'Logarithmic strain rate sensitivity parameter',
        detailedDesc: 'Dimensionless parameter C governing dynamic strength enhancement at high strain rates (10²–10⁶ s⁻¹) typical of blast impacts.'
    },
    'jc_m': {
        key: 'jc_m',
        label: 'Johnson-Cook Thermal Softening (m)',
        unit: 'dim',
        category: 'Johnson-Cook Viscoplasticity',
        shortDesc: 'Thermal softening exponent',
        detailedDesc: 'Dimensionless exponent m modeling adiabatic thermal softening as temperature approaches the melting point.'
    },
    'jc_eps0_dot': {
        key: 'jc_eps0_dot',
        label: 'Johnson-Cook Reference Strain Rate (eps0_dot)',
        unit: 's^-1',
        category: 'Johnson-Cook Viscoplasticity',
        shortDesc: 'Reference quasi-static strain rate ε₀_dot (default 1.0 s⁻¹)',
        detailedDesc: 'Reference plastic strain rate ε₀_dot normalizing the Johnson-Cook rate-hardening term (1 + C · ln(ε_dot / ε₀_dot)) and fracture rate term (1 + D4 · ln(ε_dot / ε₀_dot)). Default is 1.0 s⁻¹.'
    },
    'jc_d1': {
        key: 'jc_d1',
        label: 'Johnson-Cook Fracture D1',
        unit: 'dim',
        category: 'Johnson-Cook Damage & Fracture',
        shortDesc: 'Asymptotic high-triaxiality fracture strain D1 (set D1 = D2 = 0 to use fallback failure_strain)',
        detailedDesc: 'Constant parameter D1 in the 3D Johnson-Cook (1985) fracture locus: eps_JC(σ*) = max(0.02, D1 + D2·exp(D3·σ*))·(1 + D4·ln(ε_dot*))·(1 + D5·T*). Evaluated identically on axisymmetric tension/bulging states (|ξ| = 1, σ* >= 1/3), coupled with a hardening-governed Bai-Wierzbicki plane-strain Lode factor γ_L(ξ) = μ_L + (1 - μ_L)·ξ² (μ_L = clamp(0.65 + 0.35·n, 0.70, 0.92)), a Cockcroft-Latham major-principal-stress compression cutoff (ΔD_ductile = 0 when σ₁ <= 0), and scale-isolated Dodd-Bai/Grady sub-grid adiabatic shear-band (ASB) fracture-energy regularization across cell size h_elem. Set both D1 = 0 and D2 = 0 to use the scalar uniaxial failure_strain fallback instead. Typical calibrated values: 0.05-0.065 for 4340/AR550 steel, 0.54 for OFHC copper/brass, 0.0705 for Weldox 460E.'
    },
    'jc_d2': {
        key: 'jc_d2',
        label: 'Johnson-Cook Fracture D2',
        unit: 'dim',
        category: 'Johnson-Cook Damage & Fracture',
        shortDesc: 'Triaxiality damage multiplier D2 (Recommended: 0.2 to 5.5)',
        detailedDesc: 'Exponential triaxiality scaling coefficient D2 in the Johnson-Cook fracture criterion. Typical values: 3.44 for 4340 steel, 1.90 for AR550, 4.89 for OFHC copper/brass, 4.768 for Weldox 700E.'
    },
    'jc_d3': {
        key: 'jc_d3',
        label: 'Johnson-Cook Fracture D3',
        unit: 'dim',
        category: 'Johnson-Cook Damage & Fracture',
        shortDesc: 'Triaxiality exponent D3 (Recommended: -5.5 to -0.5)',
        detailedDesc: 'Dimensionless triaxiality exponent D3 governing fracture strain decay under hydrostatic tension (σ* = -p/q). Typical values: -2.12 for 4340 steel, -2.35 for AR550, -3.03 for OFHC copper, -1.50 for 6061-T6 aluminum.'
    },
    'jc_d4': {
        key: 'jc_d4',
        label: 'Johnson-Cook Fracture D4',
        unit: 'dim',
        category: 'Johnson-Cook Damage & Fracture',
        shortDesc: 'Strain rate damage coefficient D4 (Recommended: 0.001 to 0.02)',
        detailedDesc: 'Logarithmic strain rate sensitivity coefficient D4 in the Johnson-Cook fracture model. Typical values: 0.002 for 4340 steel, 0.014 for OFHC copper, 0.005 for 6061-T6 aluminum.'
    },
    'jc_d5': {
        key: 'jc_d5',
        label: 'Johnson-Cook Fracture D5',
        unit: 'dim',
        category: 'Johnson-Cook Damage & Fracture',
        shortDesc: 'Thermal damage coefficient D5 (Recommended: 0.5 to 4.0)',
        detailedDesc: 'Thermal softening damage coefficient D5 in the Johnson-Cook fracture model. Typical values: 0.61 for 4340 steel, 1.12 for OFHC copper, 1.60 for 6061-T6 aluminum, 3.87 for Ti-6Al-4V.'
    },
    'weibull_modulus': {
        key: 'weibull_modulus',
        label: 'Weibull Modulus (m_w)',
        unit: 'dim',
        category: 'Material Heterogeneity & Fragmentation',
        shortDesc: 'Flaw shape m_w (22-35 wrought metals, 15-20 carbide/foams, 6-12 ceramics/concrete)',
        detailedDesc: 'Dimensionless Weibull shape modulus m_w governing microstructural defect variability (COV ≈ 1.2 / m_w). Literature-calibrated regimes: 22.0 to 35.0 for vacuum-degassed wrought structural & armor steels and ductile alloys (3-5% fracture COV), 15.0 to 20.0 for 62 HRC carbide tool/AP steels & cellular foams, 7.5 to 12.0 for technical ceramics & armor glass, and 6.0 to 12.0 for concrete, masonry & intact rock.'
    },
    'weibull_scale': {
        key: 'weibull_scale',
        label: 'Weibull Scale (eta_w)',
        unit: 'dim',
        category: 'Material Heterogeneity & Fragmentation',
        shortDesc: 'Mean flaw strength scale eta_w (Default: 1.0)',
        detailedDesc: 'Dimensionless Weibull scale multiplier eta_w setting the exact mean of the spatial heterogeneity field (E[w] = eta_w when V_ref = 0; E[w] = eta_w * (V_ref / V_link)^(1 / m_w) under Griffith volume scaling). Recommended value: 1.0.'
    },
    'weibull_ref_volume': {
        key: 'weibull_ref_volume',
        label: 'Weibull Reference Volume (V_ref)',
        unit: 'm³',
        category: 'Material Heterogeneity & Fragmentation',
        shortDesc: '0.0 = RVE ductile homogenization (metals); > 0 = Griffith volume scaling (ceramics/concrete)',
        detailedDesc: 'Controls physical scale dependence. Set to 0.0 (default for all wrought ductile metals, soils, polymers & foams) for scale-free unit-mean microstructural scatter with automatic RVE spatial homogenization on coarse macro-meshes (h_elem > l_corr). Set > 0.0 for brittle weakest-link Griffith size scaling (1.0e-6 m³ = 1 cm³ for ceramics/glass, 1.0e-3 m³ = (100 mm)³ cube for concrete/masonry, 1.0e-4 m³ for rock cores, 1.0e-7 m³ for semi-brittle 62 HRC carbide steels), regularized by V_link = max(V_elem, l_corr³) for strict dx mesh independence.'
    },
    'weibull_corr_length': {
        key: 'weibull_corr_length',
        label: 'Weibull Correlation Length (l_corr)',
        unit: 'm',
        category: 'Material Heterogeneity & Fragmentation',
        shortDesc: 'Physical microstructural correlation length (guarantees dx mesh independence)',
        detailedDesc: 'Physical spatial correlation length (meters) of the two-octave isotropic 3D/2D Gaussian-to-Weibull random field evaluated in object-local coordinates. Decouples flaw cluster size from computational grid spacing dx and particle count PPC: refining dx resolves the exact same physical microstructure rather than generating sub-grid white noise. Typical values: 0.002 m (2.0 mm) for rolled armor steels & alloys, 0.0012-0.0015 m for technical ceramics & 62 HRC carbide cores, 0.030 m (30 mm) for normal-aggregate concrete, 0.008 m for UHPC, and 0.025 m for intact rock.'
    },
    'weibull_seed': {
        key: 'weibull_seed',
        label: 'Weibull Realization Seed',
        unit: 'dim',
        category: 'Material Heterogeneity & Fragmentation',
        shortDesc: 'Deterministic PRNG realization seed (Default: 42)',
        detailedDesc: 'Deterministic 32-bit integer seed initializing the SplitMix64 spatial lattice generator. Preserves exact bit-reproducible flaw fields across CPU and CUDA runs and under rigid-body object translations, while allowing distinct stochastic realizations (e.g. seeds 42, 43, 44...) for Monte Carlo V50 ballistic limit and fragmentation studies.'
    },
    'T_melt': {
        key: 'T_melt',
        label: 'Melting Temperature (T_melt)',
        unit: 'K',
        category: 'Johnson-Cook Viscoplasticity',
        shortDesc: 'Solidus melting temperature',
        detailedDesc: 'Absolute melting temperature (K) where material shear strength drops to zero.'
    },
    'T_room': {
        key: 'T_room',
        label: 'Reference Room Temperature (T_room)',
        unit: 'K',
        category: 'Johnson-Cook Viscoplasticity',
        shortDesc: 'Ambient reference temperature',
        detailedDesc: 'Reference temperature (K) for thermal softening calculations (typically 293.15 K).'
    },
    'Cp': {
        key: 'Cp',
        label: 'Specific Heat Capacity (C_p)',
        unit: 'J/(kg·K)',
        category: 'Johnson-Cook Viscoplasticity',
        shortDesc: 'Specific heat capacity at constant pressure',
        detailedDesc: 'Specific heat capacity Cp [J/(kg·K)] converting plastic work into adiabatic heat: dT = beta·sigma:deps_p / (rho·Cp).'
    },
    'mg_gamma0': {
        key: 'mg_gamma0',
        label: 'Mie-Grüneisen Parameter (Γ₀)',
        unit: 'dim',
        category: 'Mie-Grüneisen Shock EOS',
        shortDesc: 'Dimensionless Grüneisen shock parameter',
        detailedDesc: 'Grüneisen parameter Gamma_0 coupling thermal energy to pressure in shock-compressed solids: p - p_H = Gamma_0·rho·(e - e_H).'
    },
    'mg_c0': {
        key: 'mg_c0',
        label: 'Bulk Sound Speed (c₀)',
        unit: 'm/s',
        category: 'Mie-Grüneisen Shock EOS',
        shortDesc: 'Linear shock Hugoniot intercept sound speed',
        detailedDesc: 'Bulk acoustic sound speed c0 (m/s) in the uncompressed solid: U_s = c_0 + s·u_p.'
    },
    'mg_s': {
        key: 'mg_s',
        label: 'Hugoniot Slope (S)',
        unit: 'dim',
        category: 'Mie-Grüneisen Shock EOS',
        shortDesc: 'Slope of Us-Up shock velocity relationship',
        detailedDesc: 'Dimensionless slope s of the linear shock Hugoniot: U_s = c_0 + s·u_p. Reflects shock compressibility under intense blast loading.'
    },

    // --- Hyperelastic Strain Energy Models ---
    'yeoh_c10': {
        key: 'yeoh_c10',
        label: 'Yeoh C10: Initial Shear Modulus',
        unit: 'Pa',
        category: 'Hyperelastic Constitutive Models',
        shortDesc: 'Initial shear stiffness coefficient C10 (Pa)',
        detailedDesc: 'Yeoh strain energy function parameter C10 (Pa). Corresponds to initial shear modulus mu_0 = 2 * C10. Governs linear elastic response at small strains.'
    },
    'yeoh_c20': {
        key: 'yeoh_c20',
        label: 'Yeoh C20: Moderate Strain Softening',
        unit: 'Pa',
        category: 'Hyperelastic Constitutive Models',
        shortDesc: 'Secondary curvature coefficient C20 (Pa)',
        detailedDesc: 'Yeoh strain energy function parameter C20 (Pa), capturing the moderate-strain softening behavior characteristic of carbon-black filled elastomers.'
    },
    'yeoh_c30': {
        key: 'yeoh_c30',
        label: 'Yeoh C30: Large Strain Stiffening',
        unit: 'Pa',
        category: 'Hyperelastic Constitutive Models',
        shortDesc: 'Upturn hardening coefficient C30 (Pa)',
        detailedDesc: 'Yeoh strain energy function parameter C30 (Pa), capturing the dramatic upturn and polymer chain-locking stiffening at large tensile strains.'
    },
    'mr_c10': {
        key: 'mr_c10',
        label: 'Mooney-Rivlin C10',
        unit: 'Pa',
        category: 'Hyperelastic Constitutive Models',
        shortDesc: '1st deviatoric invariant coefficient C10 (Pa)',
        detailedDesc: 'Mooney-Rivlin strain energy parameter C10 (Pa), scaling dependence on the first deviatoric invariant I1.'
    },
    'mr_c01': {
        key: 'mr_c01',
        label: 'Mooney-Rivlin C01',
        unit: 'Pa',
        category: 'Hyperelastic Constitutive Models',
        shortDesc: '2nd deviatoric invariant coefficient C01 (Pa)',
        detailedDesc: 'Mooney-Rivlin strain energy parameter C01 (Pa), scaling dependence on the second deviatoric invariant I2.'
    },
    'k_bulk': {
        key: 'k_bulk',
        label: 'Bulk Modulus (K)',
        unit: 'Pa',
        category: 'Hyperelastic Constitutive Models',
        shortDesc: 'Volumetric compressibility bulk modulus (Pa)',
        detailedDesc: 'Hydrostatic bulk modulus K (Pa) governing volumetric penalty and quasi-incompressibility in hyperelastic formulations.'
    },

    // --- Concrete Damage Plasticity (CDP) ---
    'cdp_f_t0': {
        key: 'cdp_f_t0',
        label: 'CDP Initial Tensile Strength (f_t0)',
        unit: 'Pa',
        category: 'Concrete Damage Plasticity',
        shortDesc: 'Elastic peak tensile strength (Pa)',
        detailedDesc: 'Concrete Damage Plasticity initial tensile yield / cracking strength (Pa) initiating tensile softening and degradation.'
    },
    'cdp_f_c0': {
        key: 'cdp_f_c0',
        label: 'CDP Initial Compressive Yield (f_c0)',
        unit: 'Pa',
        category: 'Concrete Damage Plasticity',
        shortDesc: 'Initial linear compressive limit (Pa)',
        detailedDesc: 'Concrete Damage Plasticity initial unconfined compressive yield stress (Pa) demarcating linear elasticity from compressive plasticity.'
    },
    'cdp_g_f': {
        key: 'cdp_g_f',
        label: 'CDP Tensile Fracture Energy (G_f)',
        unit: 'N/m',
        category: 'Concrete Damage Plasticity',
        shortDesc: 'Mode I specific fracture energy (N/m = J/m²)',
        detailedDesc: 'Specific Mode I tensile fracture energy G_f (N/m = J/m²) regularizing energy dissipation across crack localization bands.'
    },
    'cdp_l_ch': {
        key: 'cdp_l_ch',
        label: 'CDP Characteristic Length (l_ch)',
        unit: 'm',
        category: 'Concrete Damage Plasticity',
        shortDesc: 'Crack band regularization length (m)',
        detailedDesc: 'Characteristic crack band width l_ch (m) based on local element/cell resolution for objective mesh-independent softening.'
    },

    // --- Hill48 Orthotropic Plasticity ---
    'hill_F': {
        key: 'hill_F',
        label: 'Hill48 Parameter F',
        unit: 'dim',
        category: 'Hill48 Orthotropic Plasticity',
        shortDesc: 'Hill48 anisotropic yield coefficient F',
        detailedDesc: 'Hill (1948) quadratic anisotropic yield function coefficient F.'
    },
    'hill_G': {
        key: 'hill_G',
        label: 'Hill48 Parameter G',
        unit: 'dim',
        category: 'Hill48 Orthotropic Plasticity',
        shortDesc: 'Hill48 anisotropic yield coefficient G',
        detailedDesc: 'Hill (1948) quadratic anisotropic yield function coefficient G.'
    },
    'hill_H': {
        key: 'hill_H',
        label: 'Hill48 Parameter H',
        unit: 'dim',
        category: 'Hill48 Orthotropic Plasticity',
        shortDesc: 'Hill48 anisotropic yield coefficient H',
        detailedDesc: 'Hill (1948) quadratic anisotropic yield function coefficient H.'
    },
    'hill_L': {
        key: 'hill_L',
        label: 'Hill48 Parameter L',
        unit: 'dim',
        category: 'Hill48 Orthotropic Plasticity',
        shortDesc: 'Hill48 anisotropic shear yield coefficient L',
        detailedDesc: 'Hill (1948) quadratic anisotropic shear yield coefficient L (yz shear plane).'
    },
    'hill_M': {
        key: 'hill_M',
        label: 'Hill48 Parameter M',
        unit: 'dim',
        category: 'Hill48 Orthotropic Plasticity',
        shortDesc: 'Hill48 anisotropic shear yield coefficient M',
        detailedDesc: 'Hill (1948) quadratic anisotropic shear yield coefficient M (xz shear plane).'
    },
    'hill_N': {
        key: 'hill_N',
        label: 'Hill48 Parameter N',
        unit: 'dim',
        category: 'Hill48 Orthotropic Plasticity',
        shortDesc: 'Hill48 anisotropic shear yield coefficient N',
        detailedDesc: 'Hill (1948) quadratic anisotropic shear yield coefficient N (xy in-plane shear).'
    },
    'hill_sigma_y0': {
        key: 'hill_sigma_y0',
        label: 'Hill48 Reference Yield (σ_y0)',
        unit: 'Pa',
        category: 'Hill48 Orthotropic Plasticity',
        shortDesc: 'Reference isotropic baseline yield (Pa)',
        detailedDesc: 'Reference isotropic yield stress sigma_y0 (Pa) for Hill48 orthotropic equivalent plastic strain evolution.'
    },

    // --- Tait Water & Shock Fluid EOS ---
    'tait_gamma': {
        key: 'tait_gamma',
        label: 'Tait Adiabatic Exponent (γ)',
        unit: 'dim',
        category: 'Tait Water & Hydrodynamic Fluids',
        shortDesc: 'Adiabatic compressibility index γ in the modified Tait EOS',
        detailedDesc: 'Empirical adiabatic index gamma (typically 7.15 for liquid water) in the modified Tait equation of state: p = B * [(rho / rho0)^gamma - 1] + p0. Higher values yield a stiffer, less compressible fluid response.',
        defaultVal: 7.15
    },
    'tait_B': {
        key: 'tait_B',
        label: 'Tait Bulk Pressure Constant (B)',
        unit: 'Pa',
        category: 'Tait Water & Hydrodynamic Fluids',
        shortDesc: 'Reference pressure scale parameter B in the Tait EOS',
        detailedDesc: 'Bulk pressure constant B (Pa) scaling fluid stiffness in the modified Tait equation of state. Related to reference acoustic bulk modulus K0 = gamma * B (3.039e8 Pa for fresh water, corresponding to K0 = 2.17 GPa).',
        defaultVal: 3.039e8
    },
    'tait_rho0': {
        key: 'tait_rho0',
        label: 'Reference Water Density (ρ₀)',
        unit: 'kg/m³',
        category: 'Tait Water & Hydrodynamic Fluids',
        shortDesc: 'Uncompressed liquid reference mass density at 1 atm and 20 °C',
        detailedDesc: 'Reference density rho0 (kg/m³) of liquid water at ambient conditions (1000 kg/m³ for fresh water, 1025 kg/m³ for seawater at 35 PSU salinity).',
        defaultVal: 1000.0
    },
    'tait_c0': {
        key: 'tait_c0',
        label: 'Acoustic Sound Speed (c₀)',
        unit: 'm/s',
        category: 'Tait Water & Hydrodynamic Fluids',
        shortDesc: 'Reference speed of sound in uncompressed water',
        detailedDesc: 'Acoustic sound speed c0 (m/s) in undisturbed liquid water (1482 m/s at 20 °C). Dictates Courant-Friedrichs-Lewy (CFL) acoustic time step stability across CFD, MPM, and FEM solvers.',
        defaultVal: 1482.0
    },
    'tait_p_cav': {
        key: 'tait_p_cav',
        label: 'Cavitation Pressure Limit (p_cav)',
        unit: 'Pa',
        category: 'Tait Water & Hydrodynamic Fluids',
        shortDesc: 'Minimum allowable tensile fluid pressure threshold',
        detailedDesc: 'Negative hydrostatic pressure cutoff limit enforcing fluid cavitation under tensile rarefaction waves (0.0 Pa for absolute pressure, -100 kPa for gauge pressure). Prevents unphysical tensile fluid stresses and numerical particle clumping.',
        defaultVal: 0.0
    },
    'tait_p0': {
        key: 'tait_p0',
        label: 'Ambient Reference Pressure (p₀)',
        unit: 'Pa',
        category: 'Tait Water & Hydrodynamic Fluids',
        shortDesc: 'Atmospheric or reference pressure added to Tait EOS',
        detailedDesc: 'Ambient/atmospheric reference pressure p0 (101325.0 Pa for absolute pressure simulations, 0.0 Pa for gauge pressure). Added to the volumetric compression term in the modified Tait equation of state to ensure positive absolute pressure and hydrostatic equilibrium.',
        defaultVal: 101325.0
    },
    'tait_viscosity': {
        key: 'tait_viscosity',
        label: 'Dynamic Shear Viscosity (μ)',
        unit: 'Pa·s',
        category: 'Tait Water & Hydrodynamic Fluids',
        shortDesc: 'Newtonian dynamic shear viscosity for physical fluid shear',
        detailedDesc: 'Dynamic shear viscosity mu (Pa·s) in the Newtonian viscous stress deviator tau = 2 * mu * dev(D). Standard value is 1.002e-3 Pa·s at 20 °C.',
        defaultVal: 1.002e-3
    },
    'tait_gruneisen': {
        key: 'tait_gruneisen',
        label: 'Water Grüneisen Parameter (Γ₀)',
        unit: 'dim',
        category: 'Tait Water & Hydrodynamic Fluids',
        shortDesc: 'Thermal shock coupling Grüneisen coefficient',
        detailedDesc: 'Dimensionless Grüneisen parameter Gamma_0 for liquid water (typically 0.28). Couples internal thermal energy to pressure in caloric Kirkwood-Bethe and Mie-Grüneisen near-field underwater explosion models.',
        defaultVal: 0.28
    },
    'tait_variant': {
        key: 'tait_variant',
        label: 'Tait Formulation Variant',
        unit: 'enum',
        category: 'Tait Water & Hydrodynamic Fluids',
        shortDesc: 'Thermodynamic coupling variant: 0=Isentropic, 1=Caloric, 2=Hugoniot',
        detailedDesc: 'Selects the water equation of state formulation: 0 = Isentropic barotropic p(rho) (Cole 1948); 1 = Caloric energy-coupled p(rho, e) with Grüneisen thermal coupling (Kirkwood-Bethe near-field); 2 = Linear shock Hugoniot reference curve Us = c0 + s*up.',
        defaultVal: 0
    },
    'tait_variant_str': {
        key: 'tait_variant_str',
        label: 'Tait Formulation Variant Name',
        unit: 'dim',
        category: 'Tait Water & Hydrodynamic Fluids',
        shortDesc: 'String name of Tait variant (Isentropic, CaloricGruneisen, ShockHugoniot)',
        detailedDesc: 'Descriptive string identifier for the Tait EOS variant used during JSON serialization and pipeline inspection.',
        defaultVal: 'Isentropic'
    },

    // --- Davis Solid Reactant EOS ---
    'davis_c0': {
        key: 'davis_c0',
        label: 'Davis Reactant Sound Speed (c₀)',
        unit: 'm/s',
        category: 'Davis Solid Reactant EOS',
        shortDesc: 'Unshocked acoustic bulk sound speed of solid explosive reactant',
        detailedDesc: 'Bulk sound speed c0 (m/s) in the solid unreacted explosive Hugoniot: U_s = c₀ + s₁(1 - V)u_p.'
    },
    'davis_s1': {
        key: 'davis_s1',
        label: 'Davis Reactant Hugoniot Slope (s₁)',
        unit: 'dim',
        category: 'Davis Solid Reactant EOS',
        shortDesc: 'First-order Hugoniot slope coefficient for unreacted solid',
        detailedDesc: 'Dimensionless slope coefficient s₁ governing nonlinear shock compression in the Davis solid reactant equation of state.'
    },
    'davis_gamma0': {
        key: 'davis_gamma0',
        label: 'Davis Reactant Grüneisen (Γ₀)',
        unit: 'dim',
        category: 'Davis Solid Reactant EOS',
        shortDesc: 'Grüneisen coefficient of unreacted solid explosive',
        detailedDesc: 'Dimensionless Grüneisen parameter Γ₀ coupling thermal energy to pressure in shock-compressed unreacted explosive reactant.'
    },
    'davis_cv': {
        key: 'davis_cv',
        label: 'Davis Reactant Specific Heat (C_v)',
        unit: 'J/(kg·K)',
        category: 'Davis Solid Reactant EOS',
        shortDesc: 'Isochoric specific heat capacity of unreacted solid',
        detailedDesc: 'Specific heat capacity at constant volume Cv [J/(kg·K)] for unreacted solid explosive.'
    },
    'davis_t0': {
        key: 'davis_t0',
        label: 'Davis Reactant Reference Temp (T₀)',
        unit: 'K',
        category: 'Davis Solid Reactant EOS',
        shortDesc: 'Reference initial temperature for unreacted explosive',
        detailedDesc: 'Ambient initial temperature T₀ (K) for unreacted explosive thermodynamics (typically 293.15 K).'
    },
    'davis_rho0': {
        key: 'davis_rho0',
        label: 'Davis Reactant Density (ρ₀)',
        unit: 'kg/m³',
        category: 'Davis Solid Reactant EOS',
        shortDesc: 'Uncompressed density of solid explosive reactant',
        detailedDesc: 'Initial unshocked solid mass density ρ₀ (kg/m³) for unreacted explosive.'
    },

    // --- Davis Product EOS ---
    'davis_a': {
        key: 'davis_a',
        label: 'Davis Product Parameter (a)',
        unit: 'dim',
        category: 'Davis Product Gas EOS',
        shortDesc: 'High-density asymptotic Grüneisen exponent',
        detailedDesc: 'Dimensionless product gas parameter a defining variable Grüneisen coefficient: Γ(v) = k - 1 + (1 - b) / (1 + a·(v/v_c)^(1/2)).'
    },
    'davis_b': {
        key: 'davis_b',
        label: 'Davis Product Parameter (b)',
        unit: 'dim',
        category: 'Davis Product Gas EOS',
        shortDesc: 'Low-density asymptotic Grüneisen parameter',
        detailedDesc: 'Dimensionless product gas parameter b governing Grüneisen transition across high-to-low expansion regimes.'
    },
    'davis_k': {
        key: 'davis_k',
        label: 'Davis Product Ratio of Specific Heats (k)',
        unit: 'dim',
        category: 'Davis Product Gas EOS',
        shortDesc: 'Asymptotic product gas gamma parameter (k = Cp / Cv)',
        detailedDesc: 'Dimensionless adiabatic index k governing expansion thermodynamics of fully reacted detonation product gases.'
    },
    'davis_vc': {
        key: 'davis_vc',
        label: 'Davis Product Characteristic Vol (v_c)',
        unit: 'dim',
        category: 'Davis Product Gas EOS',
        shortDesc: 'Characteristic relative volume scaling factor',
        detailedDesc: 'Dimensionless characteristic relative volume v_c = V / V_0 normalizing expansion along the principal isentrope.'
    },
    'davis_pc': {
        key: 'davis_pc',
        label: 'Davis Product Characteristic Pressure (p_c)',
        unit: 'Pa',
        category: 'Davis Product Gas EOS',
        shortDesc: 'Characteristic pressure scaling parameter',
        detailedDesc: 'Characteristic scaling pressure p_c (Pa) for the Davis detonation product gas isentrope.'
    },
    'davis_q_det': {
        key: 'davis_q_det',
        label: 'Davis Heat of Detonation (Q_det)',
        unit: 'J/kg',
        category: 'Davis Product Gas EOS',
        shortDesc: 'Chemical energy release per unit mass',
        detailedDesc: 'Total chemical detonation energy release Q_det (J/kg) available to drive high-pressure gas expansion upon full conversion (λ = 1.0).'
    },

    // --- CREST Kinetics ---
    'crest_b1': {
        key: 'crest_b1',
        label: 'CREST Ignition Rate (b₁)',
        unit: '1/s',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'Hot-spot ignition rate multiplier',
        detailedDesc: 'Ignition rate constant b₁ (1/s) in CREST model: dλ_ign/dt = b₁·(1 - λ)·(1 - v)^c1·exp(-s₀ / max(0, s - s_th))^m1.'
    },
    'crest_c1': {
        key: 'crest_c1',
        label: 'CREST Ignition Compression Exponent (c₁)',
        unit: 'dim',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'Volumetric compression sensitivity exponent for hot-spot ignition',
        detailedDesc: 'Dimensionless exponent c₁ scaling volumetric strain (1 - v) in the CREST ignition rate.'
    },
    'crest_m1': {
        key: 'crest_m1',
        label: 'CREST Ignition Entropy Exponent (m₁)',
        unit: 'dim',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'Entropy sensitivity exponent for hot-spot ignition',
        detailedDesc: 'Dimensionless exponent m₁ scaling the shock entropy activation barrier in hot-spot ignition.'
    },
    'crest_b2': {
        key: 'crest_b2',
        label: 'CREST Reaction Growth Rate (b₂)',
        unit: '1/s',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'Reaction growth rate multiplier',
        detailedDesc: 'Reaction growth rate constant b₂ (1/s) governing deflagration/growth transition: dλ_grow/dt = b₂·(1 - λ)·λ^c2·(1 - v)^c3·(s / s₀)^m2.'
    },
    'crest_c2': {
        key: 'crest_c2',
        label: 'CREST Progress Exponent (c₂)',
        unit: 'dim',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'Reaction progress surface area exponent',
        detailedDesc: 'Dimensionless exponent c₂ scaling reaction progress λ in the grain burning/growth rate.'
    },
    'crest_c3': {
        key: 'crest_c3',
        label: 'CREST Growth Compression Exponent (c₃)',
        unit: 'dim',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'Volumetric compression sensitivity exponent for reaction growth',
        detailedDesc: 'Dimensionless exponent c₃ scaling volumetric compression (1 - v) in reaction growth kinetics.'
    },
    'crest_m2': {
        key: 'crest_m2',
        label: 'CREST Growth Entropy Exponent (m₂)',
        unit: 'dim',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'Shock entropy sensitivity exponent for reaction growth',
        detailedDesc: 'Dimensionless exponent m₂ scaling shock entropy in the reaction growth regime.'
    },
    'crest_s0': {
        key: 'crest_s0',
        label: 'CREST Reference Entropy (s₀)',
        unit: 'J/(kg·K)',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'Reference specific shock entropy scale',
        detailedDesc: 'Characteristic shock entropy scale s₀ [J/(kg·K)] normalizing entropy accumulation in CREST kinetics.'
    },
    'crest_s_threshold': {
        key: 'crest_s_threshold',
        label: 'CREST Entropy Threshold (s_th)',
        unit: 'J/(kg·K)',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'Critical shock entropy threshold for ignition onset',
        detailedDesc: 'Specific shock entropy threshold s_th [J/(kg·K)] below which hot-spot ignition rate is strictly zero, preventing premature deflagration from acoustic waves.'
    },
    'crest_awe_K0s': {
        key: 'crest_awe_K0s',
        label: 'AWE CREST K₀s: Solid Bulk Modulus',
        unit: 'Pa',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'Reactant bulk modulus at TMD',
        detailedDesc: "Zero-pressure bulk modulus of the solid reactant in the AWE finite-strain principal isentrope: pi(f) = 3·K0s·f·(2f+1)^(5/2)·(F + f·F'/2), with f = ½((ρs/ρ0s)^(2/3) − 1) and F = exp(gA+gB+gC). Source: Handley (2006) Table 2; Cartwright (2016) Table 3.1."
    },
    'crest_awe_A1': {
        key: 'crest_awe_A1',
        label: 'AWE CREST A₁: Isentrope Coefficient 1',
        unit: 'dim',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'Low-strain polynomial coefficient',
        detailedDesc: 'Linear coefficient of gA(f) = A1·f + A2·f² + A3·f³ in the exponent of the isentrope correction F(f). Fitted to Hugoniot/isentrope data.'
    },
    'crest_awe_A2': {
        key: 'crest_awe_A2',
        label: 'AWE CREST A₂: Isentrope Coefficient 2',
        unit: 'dim',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'Quadratic polynomial coefficient',
        detailedDesc: 'Quadratic coefficient of gA(f); controls stiffening of the unreacted isentrope with compression.'
    },
    'crest_awe_A3': {
        key: 'crest_awe_A3',
        label: 'AWE CREST A₃: Isentrope Coefficient 3',
        unit: 'dim',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'Cubic polynomial coefficient',
        detailedDesc: 'Cubic coefficient of gA(f). Zero for both published sets (EDC37, PBX 9502).'
    },
    'crest_awe_B1': {
        key: 'crest_awe_B1',
        label: 'AWE CREST B₁: High-Strain Coefficient 1',
        unit: 'dim',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'High-strain branch linear term',
        detailedDesc: 'Linear coefficient of the arctan-smoothed high-strain polynomial B1·(f−fc) + B2·(f−fc)² + B3·(f−fc)³ applied above branch strain fc. Zero disables the branch (EDC37).'
    },
    'crest_awe_B2': {
        key: 'crest_awe_B2',
        label: 'AWE CREST B₂: High-Strain Coefficient 2',
        unit: 'dim',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'High-strain branch quadratic term',
        detailedDesc: 'Quadratic coefficient of the high-strain polynomial added to the isentrope exponent above fc.'
    },
    'crest_awe_B3': {
        key: 'crest_awe_B3',
        label: 'AWE CREST B₃: High-Strain Coefficient 3',
        unit: 'dim',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'High-strain branch cubic term',
        detailedDesc: 'Cubic coefficient of the high-strain polynomial. Zero for both published sets.'
    },
    'crest_awe_fc': {
        key: 'crest_awe_fc',
        label: 'AWE CREST fc: Branch Strain',
        unit: 'dim',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'Strain where high-strain branch switches on',
        detailedDesc: 'Finite strain f at which the high-strain polynomial branch is centred; used with δ in the smooth switch 0.5·(1 − (2/π)·atan((f−fc)/δ)).'
    },
    'crest_awe_delta': {
        key: 'crest_awe_delta',
        label: 'AWE CREST δ: Branch Smoothing Width',
        unit: 'dim',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'Arctan switch width',
        detailedDesc: 'Smoothing width of the branch switch. Must be > 0 for the B-polynomial to be active; zero disables the branch.'
    },
    'crest_awe_Gamma1': {
        key: 'crest_awe_Gamma1',
        label: 'AWE CREST Γ₁: Grüneisen Amplitude',
        unit: 'dim',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'Strain-dependent Grüneisen coefficient',
        detailedDesc: 'Γ(x) = γ00 + Γ1·x^m·exp(−Γ2·x), x = ρ0s/ρs. Sets the thermal-pressure response of the solid reactant.'
    },
    'crest_awe_Gamma2': {
        key: 'crest_awe_Gamma2',
        label: 'AWE CREST Γ₂: Grüneisen Decay',
        unit: 'dim',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'Grüneisen exponential decay rate',
        detailedDesc: 'Exponential decay rate in Γ(x); also enters τ = exp(−∫Γ/x dx), the integrating factor that defines shock entropy Zs.'
    },
    'crest_awe_gamma00': {
        key: 'crest_awe_gamma00',
        label: 'AWE CREST γ00: Grüneisen Floor',
        unit: 'dim',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'High-compression Grüneisen limit',
        detailedDesc: 'Asymptotic Grüneisen parameter at strong compression (published value 0.4).'
    },
    'crest_awe_m': {
        key: 'crest_awe_m',
        label: 'AWE CREST m: Grüneisen Exponent',
        unit: 'dim',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'Power on x in Γ(x)',
        detailedDesc: 'Exponent m in Γ(x) = γ00 + Γ1·x^m·exp(−Γ2·x). Published value 2.'
    },
    'crest_awe_c0': {
        key: 'crest_awe_c0',
        label: 'AWE CREST c0: Fast Rate Coefficient',
        unit: 'μs⁻²·(Mbar·cm³/g)^−c1',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'Fast-channel rate prefactor; > 0 activates AWE CREST',
        detailedDesc: 'Fast rate b1 = min(4000, c0·Zs^c1) in μs⁻². A value > 0 switches the solver from the legacy CREST model to the AWE finite-strain CREST model; 0 keeps the legacy model. Source: Handley (2006) Table 2; Cartwright (2016) Table 3.1.'
    },
    'crest_awe_c1': {
        key: 'crest_awe_c1',
        label: 'AWE CREST c1: Fast Rate Exponent',
        unit: 'dim',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'Shock-entropy exponent of fast rate',
        detailedDesc: 'Exponent on Zs in b1 = c0·Zs^c1.'
    },
    'crest_awe_c2': {
        key: 'crest_awe_c2',
        label: 'AWE CREST c2: Slow Rate Coefficient',
        unit: 'μs⁻²·(Mbar·cm³/g)^−c3',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'Slow-channel rate prefactor',
        detailedDesc: 'Slow rate b2 = min(4000, c2·Zs^c3) in μs⁻².'
    },
    'crest_awe_c3': {
        key: 'crest_awe_c3',
        label: 'AWE CREST c3: Slow Rate Exponent',
        unit: 'dim',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'Shock-entropy exponent of slow rate',
        detailedDesc: 'Exponent on Zs in b2 = c2·Zs^c3.'
    },
    'crest_awe_c6': {
        key: 'crest_awe_c6',
        label: 'AWE CREST c6: Fast Weight Coefficient',
        unit: 'μs⁻¹·(Mbar·cm³/g)^−c12',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'Fast-channel burn weight prefactor',
        detailedDesc: 'Fast weight M1 = c6·Zs^c12/√b1. Zero disables the fast channel (EDC37).'
    },
    'crest_awe_c8': {
        key: 'crest_awe_c8',
        label: 'AWE CREST c8: Slow Low-Zs Coefficient',
        unit: 'μs⁻¹·(Mbar·cm³/g)^c9',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'Low-entropy slow weight term',
        detailedDesc: 'Contributes c8·Zs^(−c9) to the slow-channel numerator in M2 = min(10, (c8·Zs^−c9 + c10·(Zs−c13)^c11)/√b2).'
    },
    'crest_awe_c9': {
        key: 'crest_awe_c9',
        label: 'AWE CREST c9: Slow Low-Zs Exponent',
        unit: 'dim',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'Exponent of the low-entropy term',
        detailedDesc: 'Exponent in the c8 term.'
    },
    'crest_awe_c10': {
        key: 'crest_awe_c10',
        label: 'AWE CREST c10: Slow High-Zs Coefficient',
        unit: 'μs⁻¹·(Mbar·cm³/g)^−c11',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'High-entropy slow weight term',
        detailedDesc: 'Coefficient of c10·(Zs − c13)^c11 in the slow-channel numerator, active for Zs > c13.'
    },
    'crest_awe_c11': {
        key: 'crest_awe_c11',
        label: 'AWE CREST c11: Slow High-Zs Exponent',
        unit: 'dim',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'Exponent of the high-entropy term',
        detailedDesc: 'Exponent in the c10 term.'
    },
    'crest_awe_c12': {
        key: 'crest_awe_c12',
        label: 'AWE CREST c12: Fast Weight Exponent',
        unit: 'dim',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'Shock-entropy exponent of fast weight',
        detailedDesc: 'Exponent on Zs in M1 = c6·Zs^c12/√b1.'
    },
    'crest_awe_c13': {
        key: 'crest_awe_c13',
        label: 'AWE CREST c13: Entropy Threshold',
        unit: 'Mbar·cm³/g',
        category: 'CREST Reactive Burn Kinetics',
        shortDesc: 'Shock entropy below which the c10 term is off',
        detailedDesc: 'Threshold shock entropy for the high-entropy slow channel; also seeds detonator-initiated Zs (2·c13, minimum 0.02).'
    },
    'initiation_radius': {
        key: 'initiation_radius',
        label: 'Detonator Hot-Spot Booster Radius',
        unit: 'm',
        category: 'Detonator & Initiation',
        shortDesc: 'Seed radius for detonator booster hot-spot initiation',
        detailedDesc: 'Radius (m) around detonator seed point where explosive material receives initial entropy/overpressure booster seed to trigger autonomous shock-to-detonation transition (SDT).'
    },
    'booster_overpressure': {
        key: 'booster_overpressure',
        label: 'Detonator Booster Overpressure',
        unit: 'Pa',
        category: 'Detonator & Initiation',
        shortDesc: 'Initial overpressure for detonator booster seed zone',
        detailedDesc: 'Initial shock overpressure (Pa) applied inside initiation radius to seed hot-spots for CREST reactive burn.'
    },

    // --- Programmed Burn Wavefront Kinetics ---
    'burn_zone_cells': {
        key: 'burn_zone_cells',
        label: 'Programmed Burn Zone Width',
        unit: 'cells',
        category: 'Programmed Wavefront Kinetics',
        shortDesc: 'Numerical reaction wavefront smearing width in cell units',
        detailedDesc: 'Number of spatial mesh/grid cells N_cells over which the programmed detonation burn progress variable λ is linearly or sinusoidally smeared across time Δt_burn = N_cells · Δx / D_cj. Prevents numerical grid oscillations and high-frequency acoustic shock ringing.'
    },
    'tau_burn_min': {
        key: 'tau_burn_min',
        label: 'Minimum Burn Duration Limit',
        unit: 's',
        category: 'Programmed Wavefront Kinetics',
        shortDesc: 'Reaction progress timescale lower bound limiter',
        detailedDesc: 'Minimum physical burn duration limiter τ_min (s) enforced on programmed reaction progress. Ensures numerical stability when mesh cell size Δx is extremely refined, preventing instantaneous energy deposition.'
    },

    // --- Lee-Tarver Ignition & Growth Kinetics ---
    'lt_I': {
        key: 'lt_I',
        label: 'Lee-Tarver Ignition Multiplier (I)',
        unit: '1/s',
        category: 'Lee-Tarver Ignition & Growth Kinetics',
        shortDesc: 'Hot-spot formation rate constant for shock ignition',
        detailedDesc: 'Frequency coefficient I (1/s) in the Lee-Tarver ignition term: dλ_ign/dt = I · (1 - λ)^b · (ρ / ρ₀ - 1 - a)^x for λ < F_ig_max. Governs rate of hot-spot creation under initial shock compression. STRICT SI: s⁻¹ (LLNL tables quote μs⁻¹; multiply by 1e6). PBX 9501: 1.4e17 s⁻¹ (= 1.4e11 μs⁻¹).'
    },
    'lt_a': {
        key: 'lt_a',
        label: 'Lee-Tarver Ignition Compression Threshold (a)',
        unit: 'dim',
        category: 'Lee-Tarver Ignition & Growth Kinetics',
        shortDesc: 'Critical volumetric compression threshold for hot-spot ignition onset',
        detailedDesc: 'Dimensionless compression parameter a. Hot-spot ignition initiates strictly when volumetric compression (ρ / ρ₀ - 1) exceeds threshold a. Below this compression level, ignition rate is zero.'
    },
    'lt_b': {
        key: 'lt_b',
        label: 'Lee-Tarver Ignition Depletion Exponent (b)',
        unit: 'dim',
        category: 'Lee-Tarver Ignition & Growth Kinetics',
        shortDesc: 'Unreacted solid reactant exponent in the ignition rate law',
        detailedDesc: 'Dimensionless exponent b scaling unreacted solid mass fraction (1 - λ)^b in the hot-spot ignition rate equation.'
    },
    'lt_x': {
        key: 'lt_x',
        label: 'Lee-Tarver Ignition Compression Exponent (x)',
        unit: 'dim',
        category: 'Lee-Tarver Ignition & Growth Kinetics',
        shortDesc: 'Shock compression sensitivity exponent in the ignition rate law',
        detailedDesc: 'Dimensionless power x governing sensitivity of hot-spot ignition to shock compression (ρ / ρ₀ - 1 - a)^x.'
    },
    'lt_G1': {
        key: 'lt_G1',
        label: 'Lee-Tarver Growth Rate Coefficient 1 (G₁)',
        unit: '1/(s·Pa^y)',
        category: 'Lee-Tarver Ignition & Growth Kinetics',
        shortDesc: 'Intermediate reaction growth rate coefficient',
        detailedDesc: 'Reaction growth multiplier G₁ (1/s) governing laminar deflagration outward from ignited hot-spots: dλ_grow1/dt = G₁ · (1 - λ)^c · λ^d · p^y for λ < F_G1_max. STRICT SI: 1/(s·Pa^y), p in Pa. LLNL value G[μs⁻¹·Mbar⁻ʸ] converts as G·1e6·(1e-11)^y. PBX 9501 (y=2): 130 → 1.3e-14.'
    },
    'lt_c': {
        key: 'lt_c',
        label: 'Lee-Tarver Growth 1 Reactant Exponent (c)',
        unit: 'dim',
        category: 'Lee-Tarver Ignition & Growth Kinetics',
        shortDesc: 'Unreacted reactant exponent for intermediate growth regime',
        detailedDesc: 'Dimensionless exponent c scaling remaining unreacted explosive (1 - λ)^c during hot-spot outward burning.'
    },
    'lt_d': {
        key: 'lt_d',
        label: 'Lee-Tarver Growth 1 Product Exponent (d)',
        unit: 'dim',
        category: 'Lee-Tarver Ignition & Growth Kinetics',
        shortDesc: 'Reacted product fraction exponent for intermediate growth regime',
        detailedDesc: 'Dimensionless exponent d scaling reaction progress λ^d, representing increasing reactive surface area as hot-spots expand.'
    },
    'lt_y': {
        key: 'lt_y',
        label: 'Lee-Tarver Growth 1 Pressure Exponent (y)',
        unit: 'dim',
        category: 'Lee-Tarver Ignition & Growth Kinetics',
        shortDesc: 'Pressure sensitivity exponent for intermediate reaction growth',
        detailedDesc: 'Dimensionless pressure exponent y scaling local pressure p^y in intermediate reaction growth.'
    },
    'lt_G2': {
        key: 'lt_G2',
        label: 'Lee-Tarver Growth Rate Coefficient 2 (G₂)',
        unit: '1/(s·Pa^z)',
        category: 'Lee-Tarver Ignition & Growth Kinetics',
        shortDesc: 'Rapid high-pressure detonation completion rate coefficient',
        detailedDesc: 'Completion rate multiplier G₂ (1/s) governing final high-pressure coalescence and transition to Chapman-Jouguet detonation: dλ_grow2/dt = G₂ · (1 - λ)^e · λ^g · p^z for λ > F_G2_min. STRICT SI: 1/(s·Pa^z), p in Pa. LLNL value converts as G·1e6·(1e-11)^z. PBX 9501 (z=2): 400 → 4.0e-14. Values implying unphysical rates are rejected at INIT.'
    },
    'lt_e': {
        key: 'lt_e',
        label: 'Lee-Tarver Completion Reactant Exponent (e)',
        unit: 'dim',
        category: 'Lee-Tarver Ignition & Growth Kinetics',
        shortDesc: 'Unreacted reactant exponent for high-pressure completion regime',
        detailedDesc: 'Dimensionless exponent e scaling (1 - λ)^e in high-pressure reaction completion kinetics.'
    },
    'lt_g': {
        key: 'lt_g',
        label: 'Lee-Tarver Completion Product Exponent (g)',
        unit: 'dim',
        category: 'Lee-Tarver Ignition & Growth Kinetics',
        shortDesc: 'Burned product fraction exponent for completion regime',
        detailedDesc: 'Dimensionless exponent g scaling λ^g during final detonation completion.'
    },
    'lt_z': {
        key: 'lt_z',
        label: 'Lee-Tarver Completion Pressure Exponent (z)',
        unit: 'dim',
        category: 'Lee-Tarver Ignition & Growth Kinetics',
        shortDesc: 'Pressure sensitivity exponent for high-pressure completion',
        detailedDesc: 'Dimensionless pressure exponent z scaling p^z during fast detonation completion.'
    },
    'lt_F_ig_max': {
        key: 'lt_F_ig_max',
        label: 'Lee-Tarver Ignition Cutoff Progress (F_ig_max)',
        unit: 'dim',
        category: 'Lee-Tarver Ignition & Growth Kinetics',
        shortDesc: 'Maximum reaction progress limit for the ignition regime',
        detailedDesc: 'Upper reaction progress limit F_ig_max (typically 0.02 - 0.05). Once λ reaches F_ig_max, hot-spot ignition ceases and reaction transitions entirely to pressure-driven growth.'
    },
    'lt_F_G1_max': {
        key: 'lt_F_G1_max',
        label: 'Lee-Tarver Growth 1 Cutoff Progress (F_G1_max)',
        unit: 'dim',
        category: 'Lee-Tarver Ignition & Growth Kinetics',
        shortDesc: 'Upper progress cutoff limit for intermediate growth regime',
        detailedDesc: 'Upper reaction progress limit F_G1_max (typically 0.30 - 1.00) beyond which intermediate slow growth terminates.'
    },
    'lt_F_G2_min': {
        key: 'lt_F_G2_min',
        label: 'Lee-Tarver Growth 2 Onset Progress (F_G2_min)',
        unit: 'dim',
        category: 'Lee-Tarver Ignition & Growth Kinetics',
        shortDesc: 'Minimum progress onset threshold for rapid detonation completion',
        detailedDesc: 'Lower reaction progress threshold F_G2_min (typically 0.30 - 0.50) above which high-pressure completion regime 2 activates to rapidly consume remaining reactant.'
    },

    // --- Unreacted JWL reactant EOS (Lee-Tarver solid pillar) and phase mixture rule ---
    'jwlr_A': { key: 'jwlr_A', label: 'Unreacted JWL Coefficient A', unit: 'Pa', category: 'Lee-Tarver Ignition & Growth Kinetics',
        shortDesc: 'Repulsive JWL coefficient of the unreacted explosive',
        detailedDesc: 'Temperature-form JWL for the solid reactant: p = A·exp(-R1·V) + B·exp(-R2·V) + ω·Cv·T/V, V = ρ0/ρ. Calibrated to shock Hugoniot data. LLNL Mbar values convert by ×1e11. PBX 9501: 7.32e14 Pa.' },
    'jwlr_B': { key: 'jwlr_B', label: 'Unreacted JWL Coefficient B', unit: 'Pa', category: 'Lee-Tarver Ignition & Growth Kinetics',
        shortDesc: 'Attractive JWL coefficient of the unreacted explosive',
        detailedDesc: 'Second JWL coefficient of the reactant EOS (negative for the published sets). Together with A it must give p(V=1, T0) ≈ 0; published rounding leaves a small residual (about -2e4 Pa for PBX 9501 against a 5.5e8 Pa scale). PBX 9501: -5.2654e9 Pa.' },
    'jwlr_R1': { key: 'jwlr_R1', label: 'Unreacted JWL R1', unit: 'dim', category: 'Lee-Tarver Ignition & Growth Kinetics',
        shortDesc: 'First JWL exponent of the unreacted explosive', detailedDesc: 'Dimensionless exponent R1 of the A term. Must be > 0. PBX 9501: 14.1.' },
    'jwlr_R2': { key: 'jwlr_R2', label: 'Unreacted JWL R2', unit: 'dim', category: 'Lee-Tarver Ignition & Growth Kinetics',
        shortDesc: 'Second JWL exponent of the unreacted explosive', detailedDesc: 'Dimensionless exponent R2 of the B term. Must be > 0. PBX 9501: 1.41.' },
    'jwlr_omega': { key: 'jwlr_omega', label: 'Unreacted JWL Grüneisen ω', unit: 'dim', category: 'Lee-Tarver Ignition & Growth Kinetics',
        shortDesc: 'Grüneisen coefficient of the unreacted explosive', detailedDesc: 'Thermal-pressure coefficient ω (constant Γ). PBX 9501: 0.8867.' },
    'jwlr_Cv': { key: 'jwlr_Cv', label: 'Unreacted Heat Capacity (per initial volume)', unit: 'Pa/K', category: 'Lee-Tarver Ignition & Growth Kinetics',
        shortDesc: 'Volumetric heat capacity of the reactant', detailedDesc: 'Cv per unit INITIAL volume (= ρ0·cv). LLNL Mbar/K converts by ×1e11 (PBX 9501: 2.7806e6 Pa/K). Sets the temperature from the thermal energy; must be > 0.' },
    'jwlr_T0': { key: 'jwlr_T0', label: 'Unreacted Reference Temperature', unit: 'K', category: 'Lee-Tarver Ignition & Growth Kinetics',
        shortDesc: 'Initial temperature of the reactant', detailedDesc: 'Reference temperature T0 at V=1 (PBX 9501: 298 K). Must be > 0.' },
    'mixture_rule': { key: 'mixture_rule', label: 'Reactant/Product Mixture Rule', unit: 'model', category: 'Lee-Tarver Ignition & Growth Kinetics',
        shortDesc: 'How unreacted and product pressures are combined',
        detailedDesc: 'Pressure Equilibrium (Volume Additive): V = (1-λ)·Vs + λ·Vp with ps(Vs, Ts) = pp(Vp) solved per point (bounded Illinois root-find, ≤24 iterations, tolerance 1e-6). Linear Blend: p = (1-λ)·ps(V) + λ·pp(V). Equilibrium is the Lee-Tarver standard; blend is kept for comparison.',
        allowedValues: ['Pressure Equilibrium (Volume Additive)', 'Linear Blend'], defaultVal: 'Pressure Equilibrium (Volume Additive)', solverScope: 'MPM+FV' },

    // --- Concrete Models (RHT, K&C, CSCM) ---
    'fc': {
        key: 'fc',
        label: 'Uniaxial Compressive Strength (f_c\')',
        unit: 'Pa',
        category: 'Concrete Mechanics',
        shortDesc: 'Quasi-static unconfined compressive strength',
        detailedDesc: 'Standard 28-day cylinder compressive strength f_c\' (Pa / MPa). Core calibration parameter for concrete yield and failure surfaces.'
    },
    'ft': {
        key: 'ft',
        label: 'Uniaxial Tensile Strength (f_t)',
        unit: 'Pa',
        category: 'Concrete Mechanics',
        shortDesc: 'Direct tensile fracture strength',
        detailedDesc: 'Direct tensile strength f_t (Pa / MPa), typically 8%–12% of compressive strength f_c\'.'
    },
    'G_f': {
        key: 'G_f',
        label: 'Specific Fracture Energy (G_f)',
        unit: 'N/m',
        category: 'Concrete Mechanics',
        shortDesc: 'Tensile fracture energy release rate',
        detailedDesc: 'Energy dissipated per unit crack area G_f (N/m or J/m²). Regularizes tensile spall softening (ep_f_tensile = 2*G_f / (f_t * h)) via the Bažant crack band model, while preserving hydrodynamic pressure-dependent failure strain under compressive blast loading.'
    },
    'moisture_content': {
        key: 'moisture_content',
        label: 'Concrete Moisture Content',
        unit: '%',
        category: 'Concrete Mechanics',
        shortDesc: 'Pore water saturation percentage',
        detailedDesc: 'Volumetric free moisture content (%). Pore water increases bulk shock stiffness and enhances dynamic rate effects under high shock pressures.'
    },
    'dif_cap_compression': {
        key: 'dif_cap_compression',
        label: 'Compressive DIF Cap',
        unit: 'dim',
        category: 'Concrete Mechanics',
        shortDesc: 'Dynamic Increase Factor limit in compression',
        detailedDesc: 'Maximum multiplier allowed on compressive strength under ultra-high strain rates (typically 2.0 to 4.0).'
    },
    'dif_cap_tension': {
        key: 'dif_cap_tension',
        label: 'Tensile DIF Cap',
        unit: 'dim',
        category: 'Concrete Mechanics',
        shortDesc: 'Dynamic Increase Factor limit in tension',
        detailedDesc: 'Maximum multiplier allowed on tensile strength under blast shock wave strain rates (typically 5.0 to 12.0).'
    },
    'directional_crack_band': {
        key: 'directional_crack_band',
        label: 'Directional Crack Band Normalization',
        category: 'Fracture Mechanics',
        shortDesc: 'Bažant projection angle normalization',
        detailedDesc: 'Normalizes crack band element characteristic length by the projection of crack normal vectors, eliminating the 41% artificial energy penalty on 45° diagonal mesh cracks.'
    },
    'nonlocal_radius': {
        key: 'nonlocal_radius',
        label: 'Plastic Strain / Non-Local Smoothing Radius',
        unit: 'm',
        category: 'Fracture Mechanics',
        shortDesc: 'Gaussian smoothing radius (0 = auto 1.25 × dx)',
        detailedDesc: 'Physical interaction radius R_c (meters) for mass-weighted Gaussian smoothing of equivalent plastic strain and damage (R_eff = max(R_c, 1.25 × dx)). Set to 0.0 for automatic 1.25 × dx mesh-scale regularization, or specify a physical length scale (e.g. 0.0005 m for fine metal shear localization or 0.05 m for concrete) to decouple fracture width from grid resolution.'
    },

    // --- FEM Structural Mechanics ---
    'integration_scheme': {
        key: 'integration_scheme',
        label: 'Domain Default Integration Scheme',
        category: 'FEM Structural Dynamics',
        shortDesc: 'Default Gauss quadrature formulation for hexahedral bodies/parts',
        detailedDesc: 'Domain-wide default hexahedral quadrature unless overridden per FEM Body or FEM Part (e.g. Hex8_SRI / SolidHex8_SRI): OnePointFB (1-pt reduced + Flanagan-Belytschko hourglass), OnePointKF (1-pt + Kosloff-Frazier), FullGauss8 (8-pt exact quadrature), or SelectiveReduced (B-bar locking-free volumetric/deviatoric split).'
    },
    'hourglass_model': {
        key: 'hourglass_model',
        label: 'Hourglass Stabilization Model',
        category: 'FEM Structural Dynamics',
        shortDesc: 'Domain default anti-hourglass zero-energy mode control (1-pt Hex8)',
        detailedDesc: 'Domain-wide default hourglass model for 1-point reduced Hex8 elements unless overridden per FEM Part: FlanaganBelytschkoStiffness (orthogonal physical stiffness), FlanaganBelytschkoViscous (velocity-based damping), or KosloffFrazier.'
    },
    'hourglass_coeff': {
        key: 'hourglass_coeff',
        label: 'Hourglass Coefficient (q_HG)',
        unit: 'dim',
        category: 'FEM Structural Dynamics',
        shortDesc: 'Hourglass stabilization gain factor',
        detailedDesc: 'Dimensionless hourglass gain (typically 0.05 to 0.15). Suppresses spurious mesh hourglassing without artificially stiffening physical bending modes.'
    },
    'contact_search_method': {
        key: 'contact_search_method',
        label: 'Broad-Phase Contact Algorithm',
        allowedValues: ['Hierarchical Octave Hash Grid', 'Linear BVH (Morton Code)', 'Element Pinball (Eroding Self-Contact)'],
        category: 'FEM Structural Dynamics',
        shortDesc: 'Broad-phase acceleration structure for penalty contact and self-contact search',
        detailedDesc: 'Selects the spatial acceleration data structure used for GPU contact neighbor queries. Hierarchical Octave Hash Grid spans 4 geometric octave levels to handle disparate element/cell sizes with atomic spatial binning. Linear BVH constructs a 30-bit Morton code binary radix bounding volume tree in parallel (Karras 2012) with stack-based register traversal for O(N log N) asymptotic scaling. Element Pinball (Eroding Self-Contact) embeds an exact inscribed sphere (Hex8 centroid or Tet4 incenter) per exposed surface element and resolves multi-body/self-contact + eroded debris impacts via 2-sweep Jacobi-relaxed velocity impulses on a 4-octave surface-only spatial hash.'
    },
    'pinball_radius_scale': {
        key: 'pinball_radius_scale',
        label: 'Pinball Inscribed Radius Scale',
        unit: 'dim',
        category: 'FEM Structural Dynamics',
        shortDesc: 'Multiplier on each element inscribed sphere radius (1.0 = exact flush co-grid contact)',
        detailedDesc: 'Scales the inscribed sphere radius R = scale × r_in used by Element Pinball self-contact (Hex8: r_in = 0.5 × cbrt(V0); Tet4: r_in = 3 × V0 / A_total). Setting 1.0 guarantees exact zero-gap flush contact on unbonded co-grid parts without t = 0 overlap artifacts.'
    },
    'erode_to_pinballs': {
        key: 'erode_to_pinballs',
        label: 'Convert Eroded Elements to Free Pinballs',
        category: 'FEM Structural Dynamics',
        shortDesc: 'Keep eroded FEM elements alive as momentum-conserving free DEM pinball spheres',
        detailedDesc: 'When enabled in Element Pinball mode, eroded elements are not deleted from momentum space; instead they transition into free DEM pinball spheres (carrying mass, velocity, radius, material ID, and temperature) that collide with remaining intact FEM surfaces, each other, and 6-face domain boundaries.'
    },
    'crack_open_erosion_ratio': {
        key: 'crack_open_erosion_ratio',
        label: 'Crack-Opening Volume Ratio Gate (V / V0)',
        unit: 'dim',
        category: 'FEM Structural Dynamics',
        shortDesc: 'Minimum tensile expansion ratio V / V0 required before a damaged element erodes (default 1.30)',
        detailedDesc: 'Prevents premature evaporation of fractured brittle cores, ceramics, or concrete under compressive confinement. Elements with Damage >= max_damage remain solid FEM carrying compressive and confined shear loads until tensile crack opening expands their volume past V / V0 >= crack_open_erosion_ratio (or until extreme distortion triggers timestep erosion).'
    },
    'voxel_size': {
        key: 'voxel_size',
        label: 'Voxel Size (h) [0 = Inherit Global]',
        unit: 'm',
        category: 'FEM Structural Dynamics',
        shortDesc: 'Global FEM voxel spacing on FEMDomain3D, or per-object override on FEMObject3D (0 = inherit global)',
        detailedDesc: 'Sets the uniform cubic voxel spacing h (meters) for all voxelised FEM bodies (STL, Box/Plate, Cylinder, Sphere). Set on FEMDomain3D as the Global FEM Voxel Size; leave at 0 on FEMObject3D to inherit the global value, or enter a positive value on any FEMObject3D to override it per object.'
    },
    'contact_penalty_scale': {
        key: 'contact_penalty_scale',
        label: 'Contact Penalty Scale Multiplier',
        unit: 'dim',
        category: 'FEM Structural Dynamics',
        shortDesc: 'Normalized Courant contact penalty fraction (0.01 to 1.0)',
        detailedDesc: 'Fraction of the maximum Courant-stable penalty stiffness (0.1 = 10% for soft contact, 1.0 = 100% of maximum stable stiffness). Mathematically bounded against explicit timestep divergence.'
    },
    'contact_damping': {
        key: 'contact_damping',
        label: 'Contact Damping Ratio (ζ_c)',
        unit: 'dim',
        category: 'FEM Structural Dynamics',
        shortDesc: 'Critical contact damping fraction (0.0 = elastic bounce, 1.0 = critical arrest)',
        detailedDesc: 'Viscous normal contact damping ratio ζ_c applied during approach (v_rel_n < 0) via c = 2 * ζ_c * √(k_stiff * m_pair). Controls restitution and suppresses high-frequency contact chatter at FEM-MPM and FEM-FEM interfaces.'
    },
    'friction_static': {
        key: 'friction_static',
        label: 'Static Friction Coefficient (μ_s)',
        unit: 'dim',
        category: 'FEM Structural Dynamics',
        shortDesc: 'Coulomb static friction coefficient',
        detailedDesc: 'Dimensionless static friction coefficient mu_s for sliding contact surfaces.'
    },
    'friction_kinetic': {
        key: 'friction_kinetic',
        label: 'Kinetic Friction Coefficient (μ_k)',
        unit: 'dim',
        category: 'FEM Structural Dynamics',
        shortDesc: 'Coulomb dynamic friction coefficient',
        detailedDesc: 'Dimensionless kinetic sliding friction coefficient mu_k.'
    },
    'convert_failed_elements_to_mpm': {
        key: 'convert_failed_elements_to_mpm',
        label: 'FEM-to-MPM Erosion Conversion',
        category: 'Hybrid Multi-Physics',
        shortDesc: 'Convert eroded FEM elements into active parent-material MPM particles',
        detailedDesc: 'Seamlessly converts failed/eroded hexahedral solid elements into active Lagrangian MPM particles of the exact same parent material, preserving parent density, EOS, plastic work, temperature, and kinematic momentum.'
    },
    'mpm_particles_per_failed_element': {
        key: 'mpm_particles_per_failed_element',
        label: 'MPM Particles Per Eroded Element',
        unit: 'particles',
        category: 'Hybrid Multi-Physics',
        shortDesc: 'Parent-material particle spawning resolution',
        detailedDesc: 'Number of discrete MPM particles spawned to represent the fractured volume of one eroded hex element of the parent material (typically 8 particles).'
    },
    'material_heterogeneity': {
        key: 'material_heterogeneity',
        label: 'Weibull Material Heterogeneity (m_v)',
        unit: 'dim',
        category: 'Fracture Mechanics',
        shortDesc: 'Statistical flaw variance across elements',
        detailedDesc: 'Weibull statistical distribution variance (0.0 = perfectly homogeneous, 0.08 = typical reinforced concrete, 0.20 = high variance masonry). Seeds realistic asymmetric fracture patterns.'
    },
    'debris_velocity_smoothing': {
        key: 'debris_velocity_smoothing',
        label: 'Debris Velocity Smoothing',
        unit: 'dim',
        category: 'Hybrid Multi-Physics',
        shortDesc: 'Momentum smoothing factor for eroded debris',
        detailedDesc: 'Diffuses violent shock ejection velocities across freshly spawned MPM debris particles to maintain numeric stability.'
    },
    'debris_clumping': {
        key: 'debris_clumping',
        label: 'Debris Aggregate Clumping',
        unit: 'dim',
        category: 'Hybrid Multi-Physics',
        shortDesc: 'Multi-element cohesion factor (0=sand, 0.4=concrete, 0.8=steel)',
        detailedDesc: 'Fuses adjacent eroding elements into cohesive macro boulders/chunks rather than dispersing as individual fine sand grains.'
    },
    'debris_max_clump_size': {
        key: 'debris_max_clump_size',
        label: 'Maximum Clump Size',
        unit: 'elements',
        category: 'Hybrid Multi-Physics',
        shortDesc: 'Maximum elements fused per cohesive boulder',
        detailedDesc: 'Upper bound on the number of adjacent failed elements merged into a single cohesive macro fragment.'
    },
    'random_seed': {
        key: 'random_seed',
        label: 'Deterministic Random Seed',
        unit: 'dim',
        category: 'Fracture Mechanics',
        shortDesc: 'Seed for reproducible fracture distributions',
        detailedDesc: 'Integer seed ensuring 100% bitwise-identical stochastic flaw distributions and crack paths across repeated runs.'
    },
    'mesh_source': {
        key: 'mesh_source',
        label: 'Mesh Generation Source',
        category: 'Structural Mechanics',
        shortDesc: 'Geometry topology generator',
        detailedDesc: 'Box Generator (analytic hexahedral brick or Freudenthal 6-tet subdivision), Cylinder Generator (polar hex or tetrahedral mesh), STL Surface Mesh (watertight CAD surface tetrahedralization), or LS-DYNA Keyword File (imported *.k mesh).'
    },
    'element_topology': {
        key: 'element_topology',
        label: 'Solid Element Formulation / Topology',
        allowedValues: ['Hex8', 'Hex8_SRI', 'Hex8_FullGauss8', 'Tet4', 'Tet4_ANP'],
        defaultVal: 'Hex8',
        category: 'FEM Structural Dynamics',
        shortDesc: 'Hex8 (Domain Default), Hex8_SRI (B-Bar), Hex8_FullGauss8, Tet4, or Tet4_ANP',
        detailedDesc: 'Per-body/part Lagrangian solid element topology and formulation override: Hex8 (inherits FEMDomain3D integration_scheme, default 1-pt reduced), Hex8_SRI (Selective Reduced Integration / Hughes B-Bar locking-free), Hex8_FullGauss8 (8-pt full Gauss quadrature), Tet4 (4-node P1 linear tetrahedron), or Tet4_ANP (2-pass Average Nodal Pressure).'
    },
    'merge_coincident_nodes': {
        key: 'merge_coincident_nodes',
        label: 'Merge Coincident Assembly Nodes',
        defaultVal: false,
        category: 'FEM Structural Dynamics',
        shortDesc: 'Automatically weld coincident boundary nodes across separate FEM parts and meshes',
        detailedDesc: 'When enabled, performs a spatial proximity search across all imported and generated FEM components during assembly initialization and welds coincident interface nodes within node_merge_tolerance into shared degrees of freedom.'
    },
    'node_merge_tolerance': {
        key: 'node_merge_tolerance',
        label: 'Coincident Node Merge Tolerance',
        unit: 'm',
        defaultVal: 1.0e-4,
        category: 'FEM Structural Dynamics',
        shortDesc: 'Spatial distance threshold for welding coincident nodes across parts',
        detailedDesc: 'Maximum Euclidean distance (meters) within which boundary nodes belonging to adjacent FEM parts or imported meshes are merged into a single shared node when Merge Coincident Assembly Nodes is enabled.'
    },
    'enable_cohesive_splitting': {
        key: 'enable_cohesive_splitting',
        label: 'Cohesive Facet Node-Splitting',
        defaultVal: false,
        category: 'Fracture Mechanics',
        shortDesc: 'Topological inter-element cohesive node splitting for grid-free fragmentation',
        detailedDesc: 'Enables topological cohesive facet node-splitting (Option C) for 3D FEM fragmentation without requiring an Eulerian MPM background grid. When an element reaches critical fracture damage (D >= 0.99), shared nodes are duplicated into pre-allocated node pools with exact mass-weighted partition of unity (m_dup = m_elem / N_nodes), conserving total mass and linear momentum to machine precision while allowing fragments to separate cleanly and interact via penalty/impulse contact.'
    },
    'cohesive_fracture_energy': {
        key: 'cohesive_fracture_energy',
        label: 'Cohesive Fracture Energy (G_c)',
        unit: 'J/m²',
        defaultVal: 1000.0,
        category: 'Fracture Mechanics',
        shortDesc: 'Critical fracture energy release rate for inter-element facet separation',
        detailedDesc: 'Critical fracture energy G_c (J/m² = N/m) governing cohesive traction-separation degradation prior to topological node splitting.'
    },
    'boundary_condition': {
        key: 'boundary_condition',
        label: 'Structural Support Constraint',
        category: 'Structural Mechanics',
        shortDesc: 'Kinematic boundary constraints',
        detailedDesc: 'Free (unconstrained free-flight), Fixed Base (clamped bottom face nodes u = 0), or Fixed Entire (fully encastre).'
    },
    'bulk_viscosity_b1': {
        key: 'bulk_viscosity_b1',
        label: 'Linear Bulk Viscosity (b₁)',
        unit: 'dim',
        category: 'FEM Structural Dynamics',
        shortDesc: 'Linear acoustic damping coefficient',
        detailedDesc: 'Standard linear bulk viscosity b1 (typically 0.06) damping high-frequency element acoustic ringing.'
    },
    'bulk_viscosity_b2': {
        key: 'bulk_viscosity_b2',
        label: 'Quadratic Bulk Viscosity (b₂)',
        unit: 'dim',
        category: 'FEM Structural Dynamics',
        shortDesc: 'Von Neumann quadratic shock viscosity',
        detailedDesc: 'Quadratic shock viscosity b2 (typically 1.20) spreading steep shock fronts over 2–3 element widths to prevent unphysical oscillations.'
    },
    'scale_factor': {
        key: 'scale_factor',
        label: 'Imported Mesh Scale Multiplier',
        unit: 'dim',
        category: 'Structural Mechanics',
        shortDesc: 'Coordinate scaling factor on import',
        detailedDesc: 'Multiplicative scale factor applied to nodal coordinates (e.g. 0.001 to convert mm to meters).'
    },

    // --- Fluid-Structure Interaction (FSI) ---
    'coupling_scheme': {
        key: 'coupling_scheme',
        label: 'FSI Coupling Algorithm',
        category: 'Fluid-Structure Interaction',
        shortDesc: 'Fluid-structure temporal synchronization',
        detailedDesc: 'Two-Way Staggered (high-fidelity 2nd-order alternating substep momentum/pressure coupling) or Sub-Cycling (multiple structural substeps per fluid step).'
    },
    'pressure_integration': {
        key: 'pressure_integration',
        label: 'Interface Pressure Integration',
        category: 'Fluid-Structure Interaction',
        shortDesc: 'Surface quadrature scheme for blast load',
        detailedDesc: '2x2 Gauss Quadrature (high-order pressure integration across element facets) or 1-Point Centroid (fast midpoint pressure).'
    },
    'uncovering_method': {
        key: 'uncovering_method',
        label: 'Fluid Cell Uncovering Formulation',
        category: 'Fluid-Structure Interaction',
        shortDesc: 'Treatment of freshly exposed vacuum cells behind moving solids',
        detailedDesc: 'Conservative IDW + Vacuum Cavity (conservatively redistributes mass/energy with cavitation pressure floor) or Ghost-Fluid Standard.'
    },
    'erosion_venting': {
        key: 'erosion_venting',
        label: 'Structural Erosion Blast Venting',
        category: 'Fluid-Structure Interaction',
        shortDesc: 'Allow blast gas venting through structural holes',
        detailedDesc: 'When structural elements erode or rupture, blast gases dynamically penetrate through the perforated opening.'
    },
    'vacuum_density': {
        key: 'vacuum_density',
        label: 'Vacuum Cavitation Floor Density',
        unit: 'kg/m³',
        category: 'Fluid-Structure Interaction',
        shortDesc: 'Minimum density floor for newly uncovered cells',
        detailedDesc: 'Baseline numerical density floor (e.g. 1.0e-6 kg/m³) applied to freshly uncovered cells before fluid inflow.'
    },
    'vacuum_pressure': {
        key: 'vacuum_pressure',
        label: 'Vacuum Cavitation Floor Pressure',
        unit: 'Pa',
        category: 'Fluid-Structure Interaction',
        shortDesc: 'Minimum pressure floor for cavitation zones',
        detailedDesc: 'Baseline numerical pressure floor (e.g. 1.0e-2 Pa) preventing negative pressures in expanding shock shadow cavities.'
    },

    // --- Virtual Gauges & Output Controls ---
    'telemetry_channel': {
        key: 'telemetry_channel',
        label: 'Telemetry Broadcast Channel',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Numeric telemetry channel index',
        detailedDesc: 'Websocket data channel index (0–3) for multiplexing live chart and contour streams.'
    },
    'plot_stride': {
        key: 'plot_stride',
        label: 'Graph Decimation Stride',
        unit: 'cells',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Spatial cell sampling interval for plots',
        detailedDesc: 'Downsampling stride for live 1D chart telemetry (1 = plot every cell, 10 = plot every 10th cell).'
    },
    'x_axis_mode': {
        key: 'x_axis_mode',
        label: 'Graph X-Axis Mode',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'X-axis coordinate display format',
        detailedDesc: 'radius (physical distance in meters) or cell_id (discrete grid index).'
    },
    'min_y': {
        key: 'min_y',
        label: 'Graph / Color Minimum Clamp',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Lower vertical axis / colormap bound',
        detailedDesc: 'Manual lower bound for telemetry graph axes or colormaps when Auto Scale is disabled.'
    },
    'max_y': {
        key: 'max_y',
        label: 'Graph / Color Maximum Clamp',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Upper vertical axis / colormap bound',
        detailedDesc: 'Manual upper bound for telemetry graph axes or colormaps when Auto Scale is disabled.'
    },
    'auto_scale': {
        key: 'auto_scale',
        label: 'Dynamic Auto-Scale',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Automatically adjust range to live min/max',
        detailedDesc: 'Dynamically fits the graph or contour range to the current minimum and maximum values in the domain.'
    },
    'log_scale': {
        key: 'log_scale',
        label: 'Logarithmic Scaling',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Display values on log10 scale',
        detailedDesc: 'Applies log10 transformation to color mapping and axes, ideal for spanning 5+ orders of blast overpressure.'
    },
    'lock_quantity_ranges': {
        key: 'lock_quantity_ranges',
        label: 'Lock Unified Field Ranges',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Locks colormap range across all slices and 3D meshes displaying the same field',
        detailedDesc: 'When enabled (default: true), all visualization elements (orthogonal slicing planes, CAD STL meshes, and obstacle surfaces) displaying the same physical field (e.g. Peak Overpressure) share a unified, synchronized colormap range, colormap, and lin/log transfer function.'
    },
    'quantity_log_scales': {
        key: 'quantity_log_scales',
        label: 'Per-Field Logarithmic Transfer Maps',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Stores log10 color transfer flags per physical field quantity',
        detailedDesc: 'Map of physical field quantities to boolean log10 scaling states to guarantee synchronized logarithmic color rendering across all active visual representations.'
    },
    'quantity_auto_scales': {
        key: 'quantity_auto_scales',
        label: 'Per-Field Auto/Manual Scale Maps',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Stores auto vs manual dynamic scaling flags per physical field quantity',
        detailedDesc: 'Map of physical field quantities to boolean auto-scaling states to guarantee synchronized automatic or manual scaling across all active visual representations.'
    },
    'quantity_colormaps': {
        key: 'quantity_colormaps',
        label: 'Per-Field Colormap Palette Maps',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Stores active false-color palette per physical field quantity',
        detailedDesc: 'Map of physical field quantities to active colormap palettes to guarantee synchronized false-color mapping across all active visual representations.'
    },
    'colormap': {
        key: 'colormap',
        label: 'Color Palette',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Visual false-color palette',
        detailedDesc: 'rainbow (classic high-contrast spectrum), plasma (perceptually uniform purple-to-yellow), viridis (blue-to-yellow), coolwarm, cividis, inferno, magma, or grayscale.'
    },
    'refresh_rate': {
        key: 'refresh_rate',
        label: 'Viewport Refresh Rate / FPS',
        unit: 's / FPS',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Live 3D viewport update frequency and streaming period',
        detailedDesc: 'Target frame streaming rate (from Max/Uncapped, 1000 FPS down to 0.001 FPS / 1000s period) for live 3D slices, particle data, and structural meshes over the network.'
    },
    'fps': {
        key: 'fps',
        label: 'Streaming FPS',
        unit: 'Hz / FPS',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Live viewport frame rate and streaming frequency',
        detailedDesc: 'Target telemetry frame delivery rate in frames per second (Hz). Bi-directionally synchronized with refresh_rate (where refresh_rate = 1.0 / fps) and persisted per simulation model across workspace saves, model switches, and JSON exports.'
    },
    'interpolate': {
        key: 'interpolate',
        label: 'Image Interpolation (Smooth)',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Bilinear texture filtering',
        detailedDesc: 'Enables bilinear GPU texture filtering for smooth contour maps instead of pixelated nearest-neighbor cells.'
    },
    'lightingEnabled': {
        key: 'lightingEnabled',
        label: 'Enable Surface Lighting',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Diffuse and specular surface shading in 3D viewport',
        detailedDesc: 'Enables real-time directional diffuse (Lambertian) and specular (Blinn-Phong) lighting across 3D CAD boundaries, fluid slices, FEM structures, and MPM particles.'
    },
    'ambientLevel': {
        key: 'ambientLevel',
        label: 'Ambient Light Level',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Base ambient illumination factor (0.0–1.0)',
        detailedDesc: 'Sets the baseline omnidirectional ambient light intensity. Modulated by Ambient Occlusion (AO) to create deep crevice shadows and contact darkening.'
    },
    'specularIntensity': {
        key: 'specularIntensity',
        label: 'Specular Highlight Intensity',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Specular reflection glossiness multiplier',
        detailedDesc: 'Controls the brightness and glossiness of Blinn-Phong specular highlights reflected off 3D obstacles and particle spheres.'
    },
    'aoEnabled': {
        key: 'aoEnabled',
        label: 'Screen-Space Ambient Occlusion (SSAO)',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Enable multi-pass SSAO depth crevice shadowing',
        detailedDesc: 'Enables multi-pass Screen-Space Ambient Occlusion (SSAO) to calculate realistic soft contact shadows, crevice darkening, and inter-object ambient occlusion across 3D geometry.'
    },
    'aoRadius': {
        key: 'aoRadius',
        label: 'SSAO Sampling Radius',
        unit: 'm',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'World/view-space hemisphere sampling radius for SSAO',
        detailedDesc: 'Controls the spatial reach of the hemispherical sampling kernel in view space. Larger radii capture broader ambient shadows across large structures; smaller radii focus on fine cracks and crevices.'
    },
    'aoIntensity': {
        key: 'aoIntensity',
        label: 'SSAO Shadow Intensity',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Occlusion darkness multiplier and contrast boost',
        detailedDesc: 'Multiplicative gain applied to the calculated occlusion factor. Higher values produce darker, more dramatic contact shadows in tight corners and cavities.'
    },
    'aoBias': {
        key: 'aoBias',
        label: 'SSAO Depth Bias Offset',
        unit: 'm',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Depth comparison bias to prevent self-shadowing acne',
        detailedDesc: 'Tolerance threshold applied during depth buffer comparison to eliminate false-positive self-occlusion artifacts along flat and planar surfaces.'
    },
    'aoSphereImpostor': {
        key: 'aoSphereImpostor',
        label: 'Sphere Impostor AO & Depth',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Raytraced 3D particle sphere shading and self-shadowing',
        detailedDesc: 'Renders MPM particle billboards with raytraced spherical normals, view-space depth displacement, and curvature-based self-ambient occlusion.'
    },
    'mpmParticleRenderMode': {
        key: 'mpmParticleRenderMode',
        label: 'MPM Particle Render Mode',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Rendering strategy for Material Point Method particles',
        detailedDesc: 'Selects the visual representation for MPM particles in the 3D viewport. Auto automatically chooses fast hardware point-lists when particle counts exceed 100,000 or when viewed from axial camera angles to prevent quad billboard overdraw bottlenecks, and uses raytraced spherical billboards for smaller counts or oblique angles. Points renders ultra-fast single-pixel hardware point primitives for maximum performance up to millions of particles. Spheres forces instanced billboard spheres with curvature depth testing and raytraced lighting.'
    },
    'mpmParticleDiameter': {
        key: 'mpmParticleDiameter',
        label: 'MPM Particle Diameter',
        unit: 'm',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Physical world-space diameter for MPM particle sphere impostors',
        detailedDesc: 'Sets the physical diameter in meters for Material Point Method (MPM) particle sphere impostors and billboard quads. When non-zero, sphere impostors scale continuously and geometrically with perspective camera distance and zoom. In Auto mode, diameter is automatically derived from the mesh spacing and particle count (Δx / ∛ppc) so that orthogonally adjacent particles in Cartesian meshing touch without overlapping, and particles in close hex packing touch along neighbor contact planes.'
    },
    'mpmParticleSize': {
        key: 'mpmParticleSize',
        label: 'MPM Particle Point Size',
        unit: 'px',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Fixed screen-space point size in pixels for point cloud rendering',
        detailedDesc: 'Sets the fixed screen-space pixel width used when physical particle diameter is set to zero or unscaled screen-space point cloud rendering is selected.'
    },
    'femShowColorbar': {
        key: 'femShowColorbar',
        label: 'Show FEM Color Bar Legend',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Toggles the on-screen CAE color bar legend for finite element fields',
        detailedDesc: 'Controls whether the floating CAE color bar legend card is rendered on the viewport overlay for finite element structural results (von Mises stress, plastic strain, pressure, damage, displacement). Displays active field range, unit, and discrete contour level bands.',
        defaultVal: true
    },
    'femWireframe': {
        key: 'femWireframe',
        label: 'Show FEM Mesh Lines / Wireframe',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Toggles discrete finite element mesh lines and boundaries',
        detailedDesc: 'Controls rendering of finite element facet edges and beam/truss 1D wireframes. When enabled, element boundaries are outlined with crisp contrasting strokes over shaded or contour surfaces.',
        defaultVal: true
    },
    'femContourLevels': {
        key: 'femContourLevels',
        label: 'FEM Contour Levels / Bands',
        unit: 'bands',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Number of discrete isocontour color bands (0 = Continuous gradient)',
        detailedDesc: 'Controls the discretization of finite element field colormapping into discrete isocontour intervals (e.g. 5, 8, 10, 12, 16, 20, 24, 32 levels) matching standard CAE post-processors like LS-PrePost, Abaqus, and ANSYS. When set to 0 or 1, continuous smooth gradient interpolation is applied.',
        defaultVal: 0
    },
    'femSmoothContours': {
        key: 'femSmoothContours',
        label: 'FEM Smooth Contours',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Enable continuous color gradient for FEM mesh contours (0 = Continuous, >1 = Banded)',
        detailedDesc: 'When enabled, renders continuous scalar field color gradients across FEM facets instead of discrete isocontour bands.',
        defaultVal: true
    },
    'femInterpolate': {
        key: 'femInterpolate',
        label: 'FEM Smooth (Nodal) Interpolation',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Interpolate element scalar values to shared mesh nodes (Smooth) vs flat per-element colors (Cell)',
        detailedDesc: 'When enabled (default), element scalar quantities are averaged to shared mesh nodes and smoothly interpolated across element faces. When disabled, each element is shaded with its uniform cell-averaged scalar value.',
        defaultVal: true
    },
    'stl_contour_levels': {
        key: 'stl_contour_levels',
        label: 'STL Contour Levels / Bands',
        unit: 'bands',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Number of discrete isocontour color bands on STL CAD surfaces (0 = Continuous gradient)',
        detailedDesc: 'Controls discretization of CFD scalar fields sampled onto STL CAD surface triangles into discrete isocontour bands (e.g. 5, 8, 10, 12, 16, 20, 24, 32) or continuous gradient (0).',
        defaultVal: 0
    },
    'stl_smooth_contours': {
        key: 'stl_smooth_contours',
        label: 'STL Continuous Contours',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Enable continuous color gradient on STL CAD surfaces instead of discrete bands',
        detailedDesc: 'When enabled, renders continuous colormap gradients across STL CAD surfaces; when disabled, quantizes colors into stl_contour_levels discrete bands.',
        defaultVal: true
    },
    'obstacles_contour_levels': {
        key: 'obstacles_contour_levels',
        label: 'Obstacles Contour Levels / Bands',
        unit: 'bands',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Number of discrete isocontour color bands on rigid obstacle surfaces (0 = Continuous gradient)',
        detailedDesc: 'Controls discretization of CFD scalar fields sampled onto rigid obstacle surfaces into discrete isocontour bands or continuous gradient (0).',
        defaultVal: 0
    },
    'obstacles_smooth_contours': {
        key: 'obstacles_smooth_contours',
        label: 'Obstacles Continuous Contours',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Enable continuous color gradient on rigid obstacle surfaces instead of discrete bands',
        detailedDesc: 'When enabled, renders continuous colormap gradients across obstacle surfaces; when disabled, quantizes colors into obstacles_contour_levels discrete bands.',
        defaultVal: true
    },
    'sliceContourLevels': {
        key: 'sliceContourLevels',
        label: 'CFD Slice Contour Levels / Bands',
        unit: 'bands',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Number of discrete isocontour color bands for CFD planar slices',
        detailedDesc: 'Controls the discretization of Eulerian CFD slice scalar fields into sharp isocontour bands across the 3D viewport and matching color bar overlays.',
        defaultVal: 0
    },
    'sliceSmoothContours': {
        key: 'sliceSmoothContours',
        label: 'CFD Slice Smooth Contours',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Enable smooth continuous gradient interpolation for CFD slice contours',
        detailedDesc: 'When enabled, renders continuous smooth scalar field gradients across Eulerian CFD slices instead of discrete isocontour bands.',
        defaultVal: true
    },
    'beamContourLevels': {
        key: 'beamContourLevels',
        label: 'Beam / Rebar Contour Levels',
        unit: 'bands',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Number of discrete isocontour color bands for 1D structural beam and rebar elements',
        detailedDesc: 'Specifies discrete color intervals for 1D beam and rebar elements independently of 2D/3D solid and shell elements.',
        defaultVal: 0
    },
    'beamSmoothContours': {
        key: 'beamSmoothContours',
        label: 'Beam Smooth Contours',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Enable smooth continuous gradient interpolation for 1D beam elements',
        detailedDesc: 'When enabled, renders continuous smooth colormap interpolation along 1D beam ribbons.',
        defaultVal: true
    },
    'mpmContourLevels': {
        key: 'mpmContourLevels',
        label: 'MPM Particle Contour Levels',
        unit: 'bands',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Number of discrete isocontour color bands for Material Point Method particles',
        detailedDesc: 'Discretizes continuous MPM particle field values into stepped color intervals matching CAE isocontour plots.',
        defaultVal: 0
    },
    'mpmSmoothContours': {
        key: 'mpmSmoothContours',
        label: 'MPM Smooth Contours',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Enable smooth continuous gradient interpolation for MPM particles',
        detailedDesc: 'When enabled, maps particle scalar quantities directly to continuous colormaps without banding.',
        defaultVal: true
    },
    'step_interval': {
        key: 'step_interval',
        label: 'Snapshot Step Interval',
        unit: 'steps',
        category: 'VTK Output',
        shortDesc: 'Save disk snapshot every N cycles',
        detailedDesc: 'Writes full simulation VTK snapshots to disk every N solver time integration steps.'
    },
    'time_interval': {
        key: 'time_interval',
        label: 'Snapshot Time Interval',
        unit: 's',
        category: 'VTK Output',
        shortDesc: 'Save disk snapshot every Δt seconds',
        detailedDesc: 'Writes simulation VTK snapshots to disk whenever physical simulation time advances by this duration.'
    },
    'vtk_format': {
        key: 'vtk_format',
        label: 'Container Format',
        category: 'VTK Output',
        shortDesc: 'Raw Binary XML (.vtu), XDMF + HDF5 (.xdmf + .h5), or ASCII',
        detailedDesc: 'Selects the file container and compression pipeline: "Binary" writes raw binary <AppendedData encoding="raw"> with Zlib compression (zero Base64 overhead); "XDMF + HDF5" writes chunked HDF5 datasets with byte-shuffle + DEFLATE filtering and zero-byte implicit Polyvertex topology for maximum compression; "ASCII" writes human-readable text.'
    },
    'compression_level': {
        key: 'compression_level',
        label: 'Zlib Compression Level',
        unit: 'level',
        category: 'VTK Output',
        shortDesc: 'DEFLATE / Zlib compression level (1 = fast, 6 = balanced, 9 = max)',
        detailedDesc: 'Controls the Zlib / HDF5 DEFLATE compression level from 1 (fastest write speed) to 9 (maximum dictionary search). Level 6 is the recommended balance of disk space reduction and I/O throughput.'
    },
    'float_precision': {
        key: 'float_precision',
        label: 'Float32 Mantissa Precision',
        category: 'VTK Output',
        shortDesc: 'IEEE-754 mantissa bit-grooming for high Zlib / byte-shuffle compression',
        detailedDesc: 'Applies round-to-nearest-even IEEE-754 mantissa bit-grooming prior to compression. "12-bit Mantissa (~4 sig. digits)" zeros the noisy bottom 11 mantissa bits on scalar/vector fields (~0.012% max relative error) and keeps 15 mantissa bits on 3D coordinates, increasing Zlib and HDF5 byte-shuffle compression ratios by 2.5x to 3.5x with zero visual difference in ParaView.'
    },
    'mpm_topology': {
        key: 'mpm_topology',
        label: 'MPM Point Cloud Topology',
        category: 'VTK Output',
        shortDesc: 'Individual vertex cells vs Single PolyVertex vs Zero-Cell Point Cloud for VTU/VTP',
        detailedDesc: '"Individual Vertices" (default & recommended) creates a dedicated VTK_VERTEX cell (type 1) for every particle, ensuring full compatibility with all ParaView filters (Threshold, Clip, Point Data to Cell Data, Glyph, Extract Selection). "Single PolyVertex" wraps all N particles into a single VTK_POLY_VERTEX cell (type 2) so particles render immediately in ParaView while eliminating per-particle offset and type arrays. "Zero-Cell Point Cloud" writes NumberOfCells="0" (saving 100% of connectivity bytes) for rendering via ParaView Point Gaussian or Glyph filters.'
    },
    'custom_filename': {
        key: 'custom_filename',
        label: 'Output File Prefix',
        category: 'VTK Output',
        shortDesc: 'Base filename for saved datasets',
        detailedDesc: 'Custom prefix string for output files. Snapshots are tagged with a 10-digit zero-padded suffix (e.g. "blast_run_01_volume_0000000100.vtu" corresponding to 10.0 µs rounded to the nominal output interval with 0.1 µs resolution for Time Interval triggering, or a 10-digit step index for Step Interval triggering). This guarantees that repeated simulation runs cleanly overwrite previous files.'
    },
    'vtk_dir': {
        key: 'vtk_dir',
        label: 'VTK Output Directory',
        category: 'VTK Output',
        shortDesc: 'Destination folder on host disk',
        detailedDesc: 'Directory path where VTK XML files (.vtu / .pvd) and HDF5 datasets are written.'
    },
    'export_slices': {
        key: 'export_slices',
        label: 'Export 2D Slices',
        category: 'VTK Output',
        shortDesc: 'Save 2D planar cut slices to VTK',
        detailedDesc: 'Exports 2D planar cross-sections of the 3D fluid domain to reduce disk storage footprint.'
    },
    'export_volumes': {
        key: 'export_volumes',
        label: 'Export Full 3D Volumes',
        category: 'VTK Output',
        shortDesc: 'Save full 3D volumetric unstructured grid',
        detailedDesc: 'Exports all 3D fluid cells to VTK XML Unstructured Grid format.'
    },
    'export_fem': {
        key: 'export_fem',
        label: 'Export FEM Mesh',
        category: 'VTK Output',
        shortDesc: 'Save Lagrangian FEM elements to VTK',
        detailedDesc: 'Exports deformed hexahedral structural elements, stress tensors, and damage fields.'
    },
    'export_mpm': {
        key: 'export_mpm',
        label: 'Export MPM Particles',
        category: 'VTK Output',
        shortDesc: 'Save Lagrangian MPM points to VTK',
        detailedDesc: 'Exports discrete material point positions, velocities, stress tensors, and temperatures.'
    },
    'export_mpm_density_grid': {
        key: 'export_mpm_density_grid',
        label: 'Export MPM Density Grid (.vts)',
        category: 'VTK Output',
        shortDesc: 'Export background grid cell particle count and mass density',
        detailedDesc: 'Exports an XML StructuredGrid (.vts) of the background Cartesian grid containing cell-wise particle density (number of particles in each background cell) and continuum mass density (kg/m^3) for seamless isosurface generation, volume rendering, and threshold filtering in ParaView.'
    },
    'export_pvd': {
        key: 'export_pvd',
        label: 'Generate ParaView PVD Collection Index',
        category: 'VTK Output',
        shortDesc: 'Write time-series .pvd manifest',
        detailedDesc: 'Generates a .pvd collection index file for one-click animation playback in ParaView.'
    },
    'export_obstacles': {
        key: 'export_obstacles',
        label: 'Export Obstacle Surfaces (STL/CSG)',
        category: 'VTK Output',
        shortDesc: 'Write 3D obstacle boundary surfaces and pressures to VTU',
        detailedDesc: 'Exports the true polygonal boundary shell of solid obstacles (rasterized from STL CAD geometry or analytic CSG primitives) into an unstructured grid VTU dataset with interpolated boundary pressures, overpressures, and impulses.'
    },
    'export_stl_faces': {
        key: 'export_stl_faces',
        label: 'Export CAD STL Faces',
        category: 'VTK Output',
        shortDesc: 'Map and export CFD results directly onto CAD STL triangles',
        detailedDesc: 'Samples the 3D Eulerian fluid state (pressure, density, peak overpressure, and positive impulse) directly onto the triangular surface facets of the loaded CAD STL geometry, saving smooth building/vehicle geometry to VTU files with a PVD time collection index.'
    },
    'stl_outside_domain': {
        key: 'stl_outside_domain',
        label: 'Outside Domain Handling',
        category: 'VTK Output',
        shortDesc: 'Strategy for CAD STL facets located outside the CFD analysis domain',
        detailedDesc: 'Specifies how fluid state quantities are populated on CAD STL vertices that lie outside the Eulerian simulation domain. "NaN (No Value)" assigns IEEE 754 quiet NaN, rendering unsimulated geometry with ParaView\'s dedicated NaN Color and preserving true blast scale ranges. "Zero (0.0)" outputs zero for all fields. "Omit Outside Faces" excludes external triangles from the exported VTU mesh entirely.'
    },
    'tessellate_stl_faces': {
        key: 'tessellate_stl_faces',
        label: 'Tessellate Large Faces to CFD Grid',
        category: 'VTK Output',
        shortDesc: 'Subdivide large CAD triangles to CFD cell resolution',
        detailedDesc: 'When enabled, CAD triangles whose edges exceed the CFD cell size are adaptively subdivided into coplanar triangles via 1-to-4 midpoint bisection during initialization. This guarantees that blast wave pressure gradients across large walls are captured at full grid resolution without losing shock front details. When disabled, raw CAD facets are exported without subdivision.'
    },
    'tessellation_max_edge': {
        key: 'tessellation_max_edge',
        label: 'Tessellation Max Edge Size',
        unit: 'm',
        category: 'VTK Output',
        shortDesc: 'Maximum allowed triangle edge length for CAD STL export',
        detailedDesc: 'Specifies the maximum permissible triangle edge length (in meters) for CAD STL surface export. Any triangle with an edge exceeding this threshold is subdivided. When set to 0.0, the CFD grid cell size (cellSize) is automatically used as the threshold.'
    },
    'export_cfd_2d': {
        key: 'export_cfd_2d',
        label: 'Export 2D CFD Grid',
        category: 'VTK Output',
        shortDesc: 'Write 2D Eulerian fluid grid to VTU',
        detailedDesc: 'Exports the 2D Cartesian or AMR Eulerian fluid mesh cells and selected thermodynamic/kinematic flow variables into VTU datasets with a ParaView PVD collection index.'
    },
    'roi_enabled': {
        key: 'roi_enabled',
        label: 'Region of Interest (ROI) Cropping',
        category: 'VTK Output',
        shortDesc: 'Crop output volume to bounding box',
        detailedDesc: 'Restricts VTK disk output to cells within specified spatial bounding coordinates, conserving disk I/O.'
    },

    // --- VTK Physical Field Export Toggles ---
    'qty_pressure': {
        key: 'qty_pressure',
        label: 'Fluid Pressure (p)',
        unit: 'Pa',
        category: 'VTK Output Fields',
        shortDesc: 'Include Eulerian fluid pressure in VTK datasets',
        detailedDesc: 'Exports cell-centered fluid pressure p [Pa] into VTK unstructured grid datasets.'
    },
    'qty_density': {
        key: 'qty_density',
        label: 'Fluid Density (ρ)',
        unit: 'kg/m³',
        category: 'VTK Output Fields',
        shortDesc: 'Include Eulerian fluid density in VTK datasets',
        detailedDesc: 'Exports total fluid mixture density rho [kg/m^3] into VTK output files.'
    },
    'qty_velocity': {
        key: 'qty_velocity',
        label: 'Velocity Vector (u)',
        unit: 'm/s',
        category: 'VTK Output Fields',
        shortDesc: 'Include fluid velocity vector field in VTK datasets',
        detailedDesc: 'Exports 3D fluid velocity vector components (ux, uy, uz) [m/s] into VTK datasets.'
    },
    'qty_energy': {
        key: 'qty_energy',
        label: 'Specific Total Energy (E)',
        unit: 'J/kg',
        category: 'VTK Output Fields',
        shortDesc: 'Include specific total energy in VTK datasets',
        detailedDesc: 'Exports total specific internal and kinetic energy E [J/kg] into VTK output files.'
    },
    'qty_reacted': {
        key: 'qty_reacted',
        label: 'Reacted Gas Fraction (α₁)',
        unit: 'fraction',
        category: 'VTK Output Fields',
        shortDesc: 'Include JWL detonation reaction product volume fraction',
        detailedDesc: 'Exports volume fraction alpha_1 of reacted high-explosive gaseous products into VTK datasets.'
    },
    'qty_unreacted': {
        key: 'qty_unreacted',
        label: 'Unreacted Solid Fraction (α₂)',
        unit: 'fraction',
        category: 'VTK Output Fields',
        shortDesc: 'Include solid unreacted explosive volume fraction',
        detailedDesc: 'Exports volume fraction alpha_2 of solid unreacted explosive reactant into VTK datasets.'
    },
    'qty_air': {
        key: 'qty_air',
        label: 'Ambient Air Fraction (α₃)',
        unit: 'fraction',
        category: 'VTK Output Fields',
        shortDesc: 'Include ambient air volume fraction',
        detailedDesc: 'Exports volume fraction alpha_3 = 1 - alpha_1 - alpha_2 of ambient air into VTK datasets.'
    },
    'qty_materials': {
        key: 'qty_materials',
        label: 'Material ID / Phase (CFD)',
        unit: 'index',
        category: 'VTK Output Fields',
        shortDesc: 'Include Eulerian material and phase index',
        detailedDesc: 'Exports discrete material/phase identifier (0: Air, 1: HE Gas, 2: Water, 3: Soil/Sediment) in Eulerian CFD datasets.'
    },
    'qty_water': {
        key: 'qty_water',
        label: 'Water Phase Fraction (α_water)',
        unit: 'fraction',
        category: 'VTK Output Fields',
        shortDesc: 'Include water fluid volume fraction',
        detailedDesc: 'Exports volume fraction alpha_water of the liquid seawater layer in Eulerian CFD datasets.'
    },
    'qty_soil': {
        key: 'qty_soil',
        label: 'Soil Phase Fraction (α_soil)',
        unit: 'fraction',
        category: 'VTK Output Fields',
        shortDesc: 'Include soil / sediment phase fraction',
        detailedDesc: 'Exports volume fraction alpha_soil of the saturated seabed sediment layer in Eulerian CFD datasets.'
    },
    'qty_overpressure': {
        key: 'qty_overpressure',
        label: 'Peak Overpressure (Δp_peak)',
        unit: 'Pa',
        category: 'VTK Output Fields',
        shortDesc: 'Include peak blast overpressure history envelope',
        detailedDesc: 'Exports cumulative peak blast overpressure envelope delta_p_peak [Pa] recorded across the simulation.'
    },
    'qty_impulse': {
        key: 'qty_impulse',
        label: 'Positive Specific Impulse (i_pos)',
        unit: 'Pa·s',
        category: 'VTK Output Fields',
        shortDesc: 'Include positive phase specific impulse integral',
        detailedDesc: 'Exports cumulative positive blast specific impulse integral i_pos = integral(max(0, p - p_0) dt) [Pa·s] into VTK datasets.'
    },
    'qty_fem_stress': {
        key: 'qty_fem_stress',
        label: 'FEM Cauchy Stress & von Mises',
        unit: 'Pa',
        category: 'VTK Output Fields',
        shortDesc: 'Include solid element stress tensor and von Mises equivalent stress',
        detailedDesc: 'Exports full Cauchy stress tensor components (sigma_xx, sigma_yy, sigma_zz, sigma_xy, sigma_yz, sigma_zx) and scalar von Mises stress.'
    },
    'qty_fem_strain': {
        key: 'qty_fem_strain',
        label: 'FEM Equivalent Plastic Strain (ε_p)',
        unit: 'dim',
        category: 'VTK Output Fields',
        shortDesc: 'Include solid element accumulated plastic strain',
        detailedDesc: 'Exports accumulated scalar equivalent plastic strain eps_p for elastoplastic solid elements.'
    },
    'qty_fem_pressure': {
        key: 'qty_fem_pressure',
        label: 'FEM Hydrostatic Pressure (p_solid)',
        unit: 'Pa',
        category: 'VTK Output Fields',
        shortDesc: 'Include solid hydrostatic pressure',
        detailedDesc: 'Exports mean normal hydrostatic pressure p = -trace(sigma)/3 in solid elements.'
    },
    'qty_fem_temp': {
        key: 'qty_fem_temp',
        label: 'FEM Element Temperature (T)',
        unit: 'K',
        category: 'VTK Output Fields',
        shortDesc: 'Include solid element thermodynamic temperature',
        detailedDesc: 'Exports dynamic element temperature T [K] resulting from adiabatic plastic work heating.'
    },
    'qty_fem_damage': {
        key: 'qty_fem_damage',
        label: 'FEM Damage Index (D)',
        unit: 'fraction',
        category: 'VTK Output Fields',
        shortDesc: 'Include scalar damage variable (0 = intact, 1 = fully failed)',
        detailedDesc: 'Exports constitutive damage state variable D [0..1] indicating material degradation, softening, and crack localization.'
    },
    'qty_fem_vel': {
        key: 'qty_fem_vel',
        label: 'FEM Nodal Velocity (v_fem)',
        unit: 'm/s',
        category: 'VTK Output Fields',
        shortDesc: 'Include nodal velocity vector in FEM output',
        detailedDesc: 'Exports nodal velocity vector components (vx, vy, vz) [m/s] on the structural mesh.'
    },
    'qty_fem_disp': {
        key: 'qty_fem_disp',
        label: 'FEM Nodal Displacement (u_fem)',
        unit: 'm',
        category: 'VTK Output Fields',
        shortDesc: 'Include nodal displacement vector in FEM output',
        detailedDesc: 'Exports cumulative nodal displacement vector components (dx, dy, dz) [m] relative to undeformed coordinates.'
    },
    'qty_mpm_stress': {
        key: 'qty_mpm_stress',
        label: 'MPM Particle Stress & von Mises',
        unit: 'Pa',
        category: 'VTK Output Fields',
        shortDesc: 'Include particle stress tensor and von Mises stress',
        detailedDesc: 'Exports Cauchy stress tensor and von Mises equivalent stress on Lagrangian material points.'
    },
    'qty_mpm_strain': {
        key: 'qty_mpm_strain',
        label: 'MPM Plastic Strain (ε_p)',
        unit: 'dim',
        category: 'VTK Output Fields',
        shortDesc: 'Include particle accumulated plastic strain',
        detailedDesc: 'Exports equivalent accumulated plastic strain on Lagrangian MPM debris particles.'
    },
    'qty_mpm_damage': {
        key: 'qty_mpm_damage',
        label: 'MPM Particle Damage (D)',
        unit: 'fraction',
        category: 'VTK Output Fields',
        shortDesc: 'Include particle scalar damage state',
        detailedDesc: 'Exports scalar damage index D [0..1] representing micro-cracking and material spall on particles.'
    },
    'qty_mpm_pressure': {
        key: 'qty_mpm_pressure',
        label: 'MPM Hydrostatic Pressure',
        unit: 'Pa',
        category: 'VTK Output Fields',
        shortDesc: 'Include hydrostatic / overburden pressure on material points',
        detailedDesc: 'Exports isotropic pressure p = -1/3 tr(sigma) on solid and fluid MPM particles (soil geostatic overburden and water pressure).'
    },
    'qty_mpm_material_id': {
        key: 'qty_mpm_material_id',
        label: 'MPM Material ID (UInt8)',
        unit: 'index',
        category: 'VTK Output Fields',
        shortDesc: 'Include compact 1-byte material identifier on material points',
        detailedDesc: 'Exports compact UInt8 (1 byte/particle) material identification index on MPM particles for multi-material coloring and thresholding in ParaView.'
    },
    'qty_mpm_object_id': {
        key: 'qty_mpm_object_id',
        label: 'MPM Object / Part ID (UInt8)',
        unit: 'index',
        category: 'VTK Output Fields',
        shortDesc: 'Include compact 1-byte object/part identifier on material points',
        detailedDesc: 'Exports compact UInt8 (1 byte/particle) object/part identification index on MPM particles for per-body filtering in ParaView.'
    },
    'qty_mpm_particle_density': {
        key: 'qty_mpm_particle_density',
        label: 'MPM Particle Density (UInt8)',
        unit: 'count',
        category: 'VTK Output Fields',
        shortDesc: 'Include compact 1-byte same-object local neighbor count within 1.8 * d_p (1..255)',
        detailedDesc: 'Exports compact UInt8 (1 byte/particle) local coordination count [1..255] within exact Euclidean radius r <= 1.8 * d_p filtered by matching object_id and failure state, with zero persistent memory footprint. Separates isolated flyers (=1), surface-smeared single particles (=1..4), thin monolayers (<=9), intact solid surfaces (~18), and 3D continuum bulk (~27).'
    },
    'qty_mpm_failed': {
        key: 'qty_mpm_failed',
        label: 'MPM Failed Flag (UInt8, diagnostic)',
        unit: 'flag',
        category: 'VTK Output Fields',
        shortDesc: 'Default OFF. 1 byte/particle: 1 if the particle has failed (has_failed or damage >= 0.99), else 0',
        detailedDesc: 'Diagnostic field written as UInt8 "Failed". Equals 1 when the constitutive state has latched failure (has_failed) or cumulative damage D >= 0.99. Use together with Damage, Melted and Jacobian to classify detached spray as intact, failed-solid or molten. Default OFF to leave VTU size unchanged.'
    },
    'qty_mpm_melted': {
        key: 'qty_mpm_melted',
        label: 'MPM Melted Flag (UInt8, diagnostic)',
        unit: 'flag',
        category: 'VTK Output Fields',
        shortDesc: 'Default OFF. 1 byte/particle: 1 if T >= T_melt of the owning object material (T_melt > T_room), else 0',
        detailedDesc: 'Diagnostic field written as UInt8 "Melted". Uses the same test as the constitutive failed-debris envelope: T_melt > T_room and particle temperature T >= T_melt of the material assigned to the particle object. Molten metal particles carry no residual shear strength by design, so this separates liquid splash from failed solid. Default OFF.'
    },
    'qty_mpm_jacobian': {
        key: 'qty_mpm_jacobian',
        label: 'MPM Jacobian J = V/V0 (diagnostic)',
        unit: 'dim',
        category: 'VTK Output Fields',
        shortDesc: 'Default OFF. Per-particle volume ratio J = V / V0 (Float32)',
        detailedDesc: 'Diagnostic field written as Float32 "Jacobian". J < 1 is compression (failed debris regains compressive pressure and frictional strength), J >= 1 is expansion or dispersal (a failed particle then has zero stress). Useful to see whether detached failed material is being stretched. Default OFF.'
    },
    'qty_mpm_temp': {
        key: 'qty_mpm_temp',
        label: 'MPM Particle Temperature (T)',
        unit: 'K',
        category: 'VTK Output Fields',
        shortDesc: 'Include particle temperature',
        detailedDesc: 'Exports thermodynamic temperature T [K] of MPM particles.'
    },
    'qty_mpm_vel': {
        key: 'qty_mpm_vel',
        label: 'MPM Particle Velocity (v_mpm)',
        unit: 'm/s',
        category: 'VTK Output Fields',
        shortDesc: 'Include particle velocity vector',
        detailedDesc: 'Exports 3D kinematic velocity vector (vx, vy, vz) [m/s] on Lagrangian material points.'
    },
    'qty_mpm_disp': {
        key: 'qty_mpm_disp',
        label: 'MPM Particle Displacement (u_mpm)',
        unit: 'm',
        category: 'VTK Output Fields',
        shortDesc: 'Include particle displacement vector',
        detailedDesc: 'Exports net spatial displacement vector (dx, dy, dz) [m] of particles from their initial seeding positions.'
    },

    // --- Viewport Charge & Detonator Display ---
    'show_charge': {
        key: 'show_charge',
        label: 'Show Explosive Charge',
        category: '3D Viewport Rendering',
        shortDesc: 'Toggles visibility of explosive charge volume in 3D viewport',
        detailedDesc: 'Controls whether the geometric representation of the explosive charge (sphere, cylinder, or block) is rendered in the 3D viewport canvas.'
    },
    'charge_solid': {
        key: 'charge_solid',
        label: 'Charge Solid Surface',
        category: '3D Viewport Rendering',
        shortDesc: 'Renders filled solid shaded geometry for explosive charge',
        detailedDesc: 'Enables opaque/translucent volumetric surface shading on the explosive charge entity.'
    },
    'charge_wireframe': {
        key: 'charge_wireframe',
        label: 'Charge Wireframe Cage',
        category: '3D Viewport Rendering',
        shortDesc: 'Renders structural wireframe outline for explosive charge',
        detailedDesc: 'Enables wireframe mesh lines around the boundary of the charge geometry.'
    },
    'charge_lighting': {
        key: 'charge_lighting',
        label: 'Charge Directional Lighting',
        category: '3D Viewport Rendering',
        shortDesc: 'Applies specular and diffuse shading to charge geometry',
        detailedDesc: 'Calculates dynamic normals, diffuse reflectance, and specular highlights on the charge surface.'
    },
    'charge_opacity': {
        key: 'charge_opacity',
        label: 'Charge Surface Opacity',
        unit: 'ratio',
        category: '3D Viewport Rendering',
        shortDesc: 'Alpha opacity level for explosive charge (0.0 - 1.0)',
        detailedDesc: 'Specifies the blending opacity of the charge volume, allowing interior structures and detonators to remain visible.'
    },
    'show_detonators': {
        key: 'show_detonators',
        label: 'Show Detonator Points',
        category: '3D Viewport Rendering',
        shortDesc: 'Toggles visibility of point ignition / detonator locations',
        detailedDesc: 'Controls rendering of 3D spherical detonator markers across the computational domain.'
    },
    'detonators_solid': {
        key: 'detonators_solid',
        label: 'Detonator Solid Core',
        category: '3D Viewport Rendering',
        shortDesc: 'Renders solid shaded core for detonator locations',
        detailedDesc: 'Enables solid spherical marker rendering for detonator initiation points.'
    },
    'detonators_wireframe': {
        key: 'detonators_wireframe',
        label: 'Detonator Wireframe Cage',
        category: '3D Viewport Rendering',
        shortDesc: 'Renders wireframe outline for detonator markers',
        detailedDesc: 'Enables crisp wireframe edges and target ring accents around detonator initiation points.'
    },
    'detonators_lighting': {
        key: 'detonators_lighting',
        label: 'Detonator Specular Lighting',
        category: '3D Viewport Rendering',
        shortDesc: 'Enables dynamic lighting highlights on detonator markers',
        detailedDesc: 'Calculates specular reflectance and surface lighting on 3D detonator geometry.'
    },
    'detonators_size': {
        key: 'detonators_size',
        label: 'Detonator Marker Scale',
        unit: 'scale',
        category: '3D Viewport Rendering',
        shortDesc: 'Visual scale factor for detonator markers in 3D viewport',
        detailedDesc: 'Multiplier for the visual marker radius of detonator points in the 3D canvas.'
    },
    'detonators_opacity': {
        key: 'detonators_opacity',
        label: 'Detonator Marker Opacity',
        unit: 'ratio',
        category: '3D Viewport Rendering',
        shortDesc: 'Alpha opacity level for detonator markers (0.0 - 1.0)',
        detailedDesc: 'Controls transparency and visibility of detonator ignition markers in the 3D viewport.'
    },

    // --- Virtual Gauges & Massive External Probes ---
    'source_mode': {
        key: 'source_mode',
        label: 'Probe Source Mode',
        category: 'Virtual Gauges & Probes',
        shortDesc: 'Source mode for gauge coordinates: manual placement or external dataset file',
        detailedDesc: 'Selects between manual in-graph gauge probe coordinates or high-performance external file streaming (CSV, binary coordinates, HDF5, or structural mesh nodes) for millions of probes.'
    },
    'external_file_path': {
        key: 'external_file_path',
        label: 'External Coordinate File',
        category: 'Virtual Gauges & Probes',
        shortDesc: 'File path to external coordinates dataset',
        detailedDesc: 'Relative or absolute filesystem path to an external coordinate file containing arbitrary probe positions. Loaded directly by BlastSolver via memory mapping.'
    },
    'external_file_format': {
        key: 'external_file_format',
        label: 'External File Format',
        category: 'Virtual Gauges & Probes',
        shortDesc: 'Format of external probe dataset file',
        detailedDesc: 'Auto-detection or explicit format: CSV (x,y,z), Flat Binary Float32 ([x,y,z] contiguous), or HDF5 dataset.'
    },
    'external_probe_count': {
        key: 'external_probe_count',
        label: 'External Probe Count',
        unit: 'count',
        category: 'Virtual Gauges & Probes',
        shortDesc: 'Total number of probes in the external dataset',
        detailedDesc: 'Read-only cached counter of discrete probe coordinates discovered and mapped from the external file.'
    },
    'export_ascii': {
        key: 'export_ascii',
        label: 'Export ASCII CSV/TSV',
        category: 'Virtual Gauges & Probes',
        shortDesc: 'Write human-readable ASCII gauge waveform tables to disk',
        detailedDesc: 'Streams synchronized multi-probe time-history columns to disk in ASCII tabular format (.csv / .txt) for immediate inspection in Python, MATLAB, or spreadsheets.'
    },
    'export_binary': {
        key: 'export_binary',
        label: 'Export Raw Binary (.bin)',
        category: 'Virtual Gauges & Probes',
        shortDesc: 'Write compact IEEE-754 binary probe waveform streams to disk',
        detailedDesc: 'Writes zero-overhead contiguous binary floating-point probe arrays for high-frequency multi-thousand-sensor instrumentation arrays.'
    },
    'export_hdf5': {
        key: 'export_hdf5',
        label: 'Export Chunked HDF5 (.h5)',
        category: 'Virtual Gauges & Probes',
        shortDesc: 'Write compressed HDF5 time-history datasets to disk',
        detailedDesc: 'Streams probe histories into self-describing, chunked HDF5 datasets with embedded probe coordinate metadata, channel units, and DEFLATE compression.'
    },
    'ascii_delimiter': {
        key: 'ascii_delimiter',
        label: 'ASCII Column Delimiter',
        category: 'Virtual Gauges & Probes',
        shortDesc: 'Field separator for ASCII gauge exports',
        detailedDesc: 'Selects Comma (,), Tab (\\t), or Space column separation when writing ASCII gauge waveform files.',
        allowedValues: ['Comma', 'Tab', 'Space'],
        defaultVal: 'Comma'
    },
    'ascii_precision': {
        key: 'ascii_precision',
        label: 'ASCII Significant Digits',
        unit: 'digits',
        category: 'Virtual Gauges & Probes',
        shortDesc: 'Floating-point decimal precision in ASCII exports (1–16)',
        detailedDesc: 'Number of significant decimal digits written per physical sample in ASCII gauge tables (default 6; increase to 12–15 for double-precision acoustic impulse integration).'
    },
    'include_header': {
        key: 'include_header',
        label: 'Include Metadata Header',
        category: 'Virtual Gauges & Probes',
        shortDesc: 'Write column names, physical units, and probe coordinates header',
        detailedDesc: 'Prepends commented probe coordinate metadata and explicit channel header names to exported ASCII gauge files.'
    },
    'output_dir': {
        key: 'output_dir',
        label: 'Gauge Output Directory',
        category: 'Virtual Gauges & Probes',
        shortDesc: 'Host directory path for exported gauge time-history files',
        detailedDesc: 'Target filesystem folder where ASCII, Binary, and HDF5 virtual gauge waveform files are saved during simulation execution.'
    },
    'sampling_stride_steps': {
        key: 'sampling_stride_steps',
        label: 'Sampling Step Stride',
        unit: 'steps',
        category: 'Virtual Gauges & Probes',
        shortDesc: 'Sample probes once every N hydrodynamic time steps',
        detailedDesc: 'Subsampling stride factor along the temporal dimension. Decouples acoustic CFL stability steps (e.g. 0.05 µs) from physical sensor acquisition (e.g. 2.0 µs).'
    },
    'external_bounds_min_x': {
        key: 'external_bounds_min_x',
        label: 'Bounds Min X',
        unit: 'm',
        category: 'Virtual Gauges & Probes',
        shortDesc: 'Minimum X bounding coordinate of probe dataset',
        detailedDesc: 'Lower spatial limit of the bounding box enclosing all active probes along the X axis.'
    },
    'external_bounds_max_x': {
        key: 'external_bounds_max_x',
        label: 'Bounds Max X',
        unit: 'm',
        category: 'Virtual Gauges & Probes',
        shortDesc: 'Maximum X bounding coordinate of probe dataset',
        detailedDesc: 'Upper spatial limit of the bounding box enclosing all active probes along the X axis.'
    },
    'external_bounds_min_y': {
        key: 'external_bounds_min_y',
        label: 'Bounds Min Y',
        unit: 'm',
        category: 'Virtual Gauges & Probes',
        shortDesc: 'Minimum Y bounding coordinate of probe dataset',
        detailedDesc: 'Lower spatial limit of the bounding box enclosing all active probes along the Y axis.'
    },
    'external_bounds_max_y': {
        key: 'external_bounds_max_y',
        label: 'Bounds Max Y',
        unit: 'm',
        category: 'Virtual Gauges & Probes',
        shortDesc: 'Maximum Y bounding coordinate of probe dataset',
        detailedDesc: 'Upper spatial limit of the bounding box enclosing all active probes along the Y axis.'
    },
    'external_bounds_min_z': {
        key: 'external_bounds_min_z',
        label: 'Bounds Min Z',
        unit: 'm',
        category: 'Virtual Gauges & Probes',
        shortDesc: 'Minimum Z bounding coordinate of probe dataset',
        detailedDesc: 'Lower spatial limit of the bounding box enclosing all active probes along the Z axis.'
    },
    'external_bounds_max_z': {
        key: 'external_bounds_max_z',
        label: 'Bounds Max Z',
        unit: 'm',
        category: 'Virtual Gauges & Probes',
        shortDesc: 'Maximum Z bounding coordinate of probe dataset',
        detailedDesc: 'Upper spatial limit of the bounding box enclosing all active probes along the Z axis.'
    },

    // --- Live Text Telemetry & Diagnostics ---
    'stream_layout': {
        key: 'stream_layout',
        label: 'Stream Layout Mode',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Multi-line page, boxed cards, dual-deck, or monospaced columnar formatting',
        detailedDesc: 'Selects telemetry display mode: Live Page (In-Place) for a multi-line curses-style dashboard updating in place; Multi-Line Cards for boxed chronological cards; Dual-Deck (Page + Log) for a pinned top page with scrolling diagnostic logs; Columnar (Fixed-Width) for monospaced tables with sticky headers; Ultra-Compact for narrow side panels; or Standard Log for sequential messages.'
    },
    'filter_level': {
        key: 'filter_level',
        label: 'Terminal Filter Level',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Filters text messages displayed in the terminal stream',
        detailedDesc: 'Filters the live stream: All shows all step metrics and engine log messages; Metrics Only isolates step performance data; Logs Only shows solver diagnostics and event messages.'
    },
    'timestamp_mode': {
        key: 'timestamp_mode',
        label: 'Timestamp Format',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Timestamp prefix format on log lines',
        detailedDesc: 'Configures line prefixes: None for maximal horizontal compactness, Relative (+s.ms) for runtime duration since solver startup, or Clock (HH:MM:SS) for absolute wallclock timestamps.'
    },
    'show_timing_breakdown': {
        key: 'show_timing_breakdown',
        label: 'Show Phase Timing Breakdown',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Displays separate PHYS, IO, and COM timing columns',
        detailedDesc: 'Breaks down per-step wallclock time into physics computation kernel time (PHYS), disk I/O and VTK/HDF5 output time (IO), and telemetry serialization/transmission time (COM).'
    },
    'show_memory': {
        key: 'show_memory',
        label: 'Show Memory Allocation (RAM / VRAM)',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Displays process host RAM and GPU VRAM usage columns',
        detailedDesc: 'Reports resident process host RAM (RSS) and allocated CUDA GPU VRAM in megabytes or gigabytes.'
    },
    'show_wallclock': {
        key: 'show_wallclock',
        label: 'Show Cumulative Wallclock',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Displays total elapsed wallclock time column',
        detailedDesc: 'Shows the cumulative wallclock execution time of the active simulation model in seconds.'
    },
    'show_dt': {
        key: 'show_dt',
        label: 'Show Timestep (dt)',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Displays current numerical timestep column',
        detailedDesc: 'Shows the adaptive time step Δt computed from acoustic, hydrodynamic, or Courant-Friedrichs-Lewy (CFL) stability criteria.'
    },
    'font_size': {
        key: 'font_size',
        label: 'Terminal Font Size',
        unit: 'px',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Monospaced text font size in pixels (8px - 22px)',
        detailedDesc: 'Sets the font size for the terminal viewport. Can also be interactively adjusted by holding Ctrl and scrolling the mouse wheel over the terminal or canvas node.'
    },
    'buffer_capacity': {
        key: 'buffer_capacity',
        label: 'History Buffer Capacity',
        unit: 'lines',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Maximum rolling history lines preserved in memory (25 - 500)',
        detailedDesc: 'Limits the rolling line buffer to prevent browser memory exhaustion during extended simulation runs.'
    },
    'beamRadius': {
        key: 'beamRadius',
        label: 'Beam Outer Tube Radius',
        unit: 'm',
        category: '3D Viewport & Visuals',
        shortDesc: 'Outer radius of visualized 3D structural beam cylinders',
        detailedDesc: 'Specifies the outer cylinder radius (in meters) used when rendering solid 3D structural beam elements in the WebGPU/HTML5 canvas viewport.'
    },
    'rebarRadius': {
        key: 'rebarRadius',
        label: 'Rebar Strand Outer Radius',
        unit: 'm',
        category: '3D Viewport & Visuals',
        shortDesc: 'Outer radius of visualized 3D embedded rebar cylinders',
        detailedDesc: 'Specifies the outer cylinder radius (in meters) used when rendering solid 3D reinforced rebar strands in the WebGPU/HTML5 canvas viewport.'
    },
    'rebar_diameter': {
        key: 'rebar_diameter',
        label: 'Rebar Bar Diameter',
        unit: 'm',
        category: '3D FEM Structural Mesh',
        shortDesc: 'Nominal diameter of circular beam/rebar reinforcement bars',
        detailedDesc: 'Specifies the circular cross-section diameter (in meters) for structural reinforcement bars. In the Kim et al. (2022) Vented Concrete Cubicle model, the simulation uses 9.53 mm (0.00953 m, area = 71.33 mm²) corresponding to the HD10 rebar specification. Automatically updates cross-sectional area A = π × d² / 4 and principal moments of inertia I2, I3, and J.'
    },
    'diameter': {
        key: 'diameter',
        label: 'Cross-Section Outer Diameter',
        unit: 'm',
        category: '3D FEM Structural Mesh',
        shortDesc: 'Outer circular cross-section diameter for 1D beams and rebars',
        detailedDesc: 'Specifies the circular rod/bar outer diameter d (in meters) on FEMBeam3D and FEMRebar3D elements (d = 2 × radius), automatically deriving cross-sectional area A = π × (d/2)² and flexural inertia.'
    },
    'cross_section_area': {
        key: 'cross_section_area',
        label: 'Cross-Sectional Area (A)',
        unit: 'm²',
        category: '3D FEM Structural Mesh',
        shortDesc: 'Structural beam/truss cross-sectional area',
        detailedDesc: 'Explicit cross-sectional area A (m²) for standalone 3D Timoshenko beam and truss rebar members. Overrides A = π × r² when specified.'
    },
    'beam_area': {
        key: 'beam_area',
        label: 'Beam Cross-Sectional Area',
        unit: 'm²',
        category: '3D FEM Structural Mesh',
        shortDesc: 'Cross-sectional area of structural frame beams',
        detailedDesc: 'Cross-sectional area A (m²) for structural frame beam members used in axial stiffness EA/L and fiber stress evaluation.'
    },
    'rebar_area': {
        key: 'rebar_area',
        label: 'Rebar Cross-Sectional Area',
        unit: 'm²',
        category: '3D FEM Structural Mesh',
        shortDesc: 'Cross-sectional steel area of embedded reinforcement bar',
        detailedDesc: 'Cross-sectional area A (m²) of an individual reinforcement bar used for axial stiffness EA/L and bond/embedded coupling forces.'
    },
    'node1_x': {
        key: 'node1_x',
        label: 'Start Endpoint X',
        unit: 'm',
        category: '3D FEM Structural Mesh',
        shortDesc: 'Global X coordinate of structural beam/rebar start node',
        detailedDesc: 'Initial global X position (meters) of endpoint node 1 for standalone 3D FEM beam or rebar elements.'
    },
    'node1_y': {
        key: 'node1_y',
        label: 'Start Endpoint Y',
        unit: 'm',
        category: '3D FEM Structural Mesh',
        shortDesc: 'Global Y coordinate of structural beam/rebar start node',
        detailedDesc: 'Initial global Y position (meters) of endpoint node 1 for standalone 3D FEM beam or rebar elements.'
    },
    'node1_z': {
        key: 'node1_z',
        label: 'Start Endpoint Z',
        unit: 'm',
        category: '3D FEM Structural Mesh',
        shortDesc: 'Global Z coordinate of structural beam/rebar start node',
        detailedDesc: 'Initial global Z position (meters) of endpoint node 1 for standalone 3D FEM beam or rebar elements.'
    },
    'node2_x': {
        key: 'node2_x',
        label: 'End Endpoint X',
        unit: 'm',
        category: '3D FEM Structural Mesh',
        shortDesc: 'Global X coordinate of structural beam/rebar end node',
        detailedDesc: 'Initial global X position (meters) of endpoint node 2 for standalone 3D FEM beam or rebar elements.'
    },
    'node2_y': {
        key: 'node2_y',
        label: 'End Endpoint Y',
        unit: 'm',
        category: '3D FEM Structural Mesh',
        shortDesc: 'Global Y coordinate of structural beam/rebar end node',
        detailedDesc: 'Initial global Y position (meters) of endpoint node 2 for standalone 3D FEM beam or rebar elements.'
    },
    'node2_z': {
        key: 'node2_z',
        label: 'End Endpoint Z',
        unit: 'm',
        category: '3D FEM Structural Mesh',
        shortDesc: 'Global Z coordinate of structural beam/rebar end node',
        detailedDesc: 'Initial global Z position (meters) of endpoint node 2 for standalone 3D FEM beam or rebar elements.'
    },
    'viewport_refresh_rate': {
        key: 'viewport_refresh_rate',
        label: 'Viewport Refresh Frame Rate',
        unit: 'Hz',
        category: '3D Viewport & Visuals',
        shortDesc: 'Target frame rate for viewport 3D rendering',
        detailedDesc: 'Sets the target render loop refresh rate (1 to 60 Hz) for the viewport 3D worker thread to balance frame smoothness against GPU compute load.'
    },

    // --- Marine Blast, Hydrostatic Stratification & Geotechnical Foundations ---
    'undex_coupling_method': {
        key: 'undex_coupling_method',
        label: 'UNDEX Multi-Physics Coupling Architecture',
        unit: 'mode',
        category: 'Solver Numerics',
        shortDesc: 'Selects the architectural solver pipeline for underwater explosion modeling',
        detailedDesc: 'Options: LocalCurvedDAA (fast boundary element acoustic approximation), HighFidelityCFD (3D multi-material Eulerian fluid-structure grid), ZonalHybrid_MPM_FV_FEM (coupled Eulerian gas bubble, near-field Lagrangian MPM water sleeve & casing, and far-field Hex8 FEM seabed foundation).',
        allowedValues: ['LocalCurvedDAA', 'HighFidelityCFD', 'ZonalHybrid_MPM_FV_FEM'],
        defaultVal: 'ZonalHybrid_MPM_FV_FEM'
    },
    'water_surface_z': {
        key: 'water_surface_z',
        label: 'Water Surface Elevation',
        unit: 'm',
        category: 'Domain & Discretization',
        shortDesc: 'Vertical elevation of undisturbed water surface',
        detailedDesc: 'Specifies the free surface water elevation (m) along the vertical coordinate. Cells above this elevation are initialized as atmospheric air, and cells below are initialized as hydrostatic seawater.',
        defaultVal: 10.0
    },
    'seabed_surface_z': {
        key: 'seabed_surface_z',
        label: 'Seabed Mudline Elevation',
        unit: 'm',
        category: 'Domain & Discretization',
        shortDesc: 'Vertical elevation of geotechnical seabed mudline',
        detailedDesc: 'Specifies the mudline elevation (m) separating the water column from the saturated sediment foundation. Cells below this level evaluate geostatic effective stress using the lateral earth pressure coefficient K0.',
        defaultVal: 2.0
    },
    'k0_earth_pressure': {
        key: 'k0_earth_pressure',
        label: 'At-Rest Lateral Earth Pressure Ratio K₀',
        unit: 'ratio',
        category: 'Domain & Discretization',
        shortDesc: 'Jaky at-rest lateral earth pressure coefficient K0 = 1 - sin(φ)',
        detailedDesc: 'Ratio of horizontal effective geostatic stress to vertical effective overburden stress: sigma_h = K0 * sigma_v. Enforces initial geostatic stress equilibrium in the seabed foundation before shock impingement.',
        defaultVal: 0.50
    },
    'gravity_z': {
        key: 'gravity_z',
        label: 'Vertical Gravity Acceleration',
        unit: 'm/s²',
        category: 'Physics & Stratification',
        shortDesc: 'Gravitational acceleration vector component in vertical Z-direction',
        detailedDesc: 'Specifies the vertical gravitational acceleration acting on the fluid and soil columns (typically -9.81 m/s²). Drives hydrostatic water stratification and geostatic earth pressures.',
        defaultVal: -9.81
    },
    'nearfield_sleeve_radius': {
        key: 'nearfield_sleeve_radius',
        label: 'Near-Field MPM Water Sleeve Radius',
        unit: 'm',
        category: 'Domain & Discretization',
        shortDesc: 'Radial extent of Lagrangian MPM water sleeve surrounding explosive source',
        detailedDesc: 'Radius (m) of the spherical Lagrangian particle sleeve capturing cavitation, cavitation closure water-hammer, and droplet splash before transmitting acoustic waves to the Eulerian far field. Coupling is an overlapping Schwarz exchange on the co-located grid: (1) FV -> MPM: cells just outside R act as ghost material points carrying the FV state (p, ρ, u); they add mass, momentum and the stress-divergence force `f_i += V_g · p_FV · ∇N_i` to the sleeve boundary nodes with the same shape functions as P2G, so the outer face sees the continuing water impedance `ρc` rather than a free surface. (2) MPM -> FV: inside the overlap band `[R - overlap, R]` the FV state is blended toward the MPM grid state with a smoothstep weight (fully MPM for `r < R - overlap`). Particles crossing R leave the subdomain (the FV carries the outflow). Exchange is explicit and lagged by one step.',
        defaultVal: 2.5
    },
    'vertical_sleeve_breach': {
        key: 'vertical_sleeve_breach',
        label: 'Vertical Plume Sleeve Breach to Sky',
        unit: 'bool',
        category: 'Domain & Discretization',
        shortDesc: 'Extends Lagrangian particle sleeve upward through the water surface into the atmosphere',
        detailedDesc: 'When enabled, extends the Lagrangian MPM domain vertically to the sky boundary, allowing unbroken Eulerian-Lagrangian tracking of explosive water plume venting, Rayleigh-Taylor instability fingers, and ballistic droplet throw.',
        defaultVal: false
    },
    'weber_breakup_threshold': {
        key: 'weber_breakup_threshold',
        label: 'Dynamic Droplet Weber Breakup Threshold',
        unit: 'ratio',
        category: 'Fluid-Structure Interaction',
        shortDesc: 'Critical aerodynamic Weber number We_crit for secondary droplet breakup',
        detailedDesc: 'Governs aerodynamic droplet shattering in the explosive plume: We = rho_air * |u_rel|^2 * d_drop / sigma_surf. When We exceeds this threshold (default 12.0), parent water particles undergo Taylor-analogy secondary atomization.',
        defaultVal: 12.0
    },
    'water_discretization_mode': {
        key: 'water_discretization_mode',
        label: 'Water Discretization Mode',
        unit: 'mode',
        category: 'Domain & Discretization',
        shortDesc: 'Discretization mode for the water column (Pure FV vs LPTP Phase Tracking vs Full Column LPTP)',
        detailedDesc: 'Selects the water discretization architecture: Pure_FV (High-order Eulerian finite volume everywhere, no particles, shockwaves penetrate seamlessly with exact conservation), LPTP_Phase_Tracking_Sleeve (Lagrangian Phase Tracking Particles in charge/bubble near-field with partition-of-unity remap), or Full_Column_LPTP_Cylinder (column-spanning LPTP interface tracking).',
        allowedValues: ['Pure_FV', 'LPTP_Phase_Tracking_Sleeve', 'Full_Column_LPTP_Cylinder'],
        defaultVal: 'Pure_FV'
    },
    'phase_particle_ppc': {
        key: 'phase_particle_ppc',
        label: 'Phase Tracking Particles Per Cell (PPC)',
        unit: 'count',
        category: 'Domain & Discretization',
        shortDesc: 'Number of Lagrangian phase tracking particles seeded per Eulerian cell in nearfield sleeve',
        detailedDesc: 'Controls particle seeding density for Lagrangian Phase Tracking Particles (LPTP). Values (e.g. 8 or 27) resolve intricate bubble interfacial wrinkles and multilateral contact boundaries with exact partition-of-unity volume remapping to Eulerian CFD cells.',
        defaultVal: 8
    },
    'showPhaseParticles': {
        key: 'showPhaseParticles',
        label: 'Show Phase Tracking Particles',
        unit: 'bool',
        category: 'Visualization & Rendering',
        shortDesc: 'Toggle 3D rendering of Lagrangian phase tracking particles',
        detailedDesc: 'Controls whether Lagrangian phase tracking particles are rendered in the 3D viewport (WebGPU billboard spheres / WebGL point clouds).',
        defaultVal: true
    },
    'phaseParticleQuantity': {
        key: 'phaseParticleQuantity',
        label: 'Phase Tracking Particle Color Scalar',
        unit: 'mode',
        category: 'Visualization & Rendering',
        shortDesc: 'Scalar field used to color phase tracking particles (discrete phase vs fluid velocity)',
        detailedDesc: 'Selects coloring mode: "phase" uses distinct material palettes (Orange: JWL Gas, Amber: Unreacted HE, Cyan: Liquid Water, Silver: Casing, Ochre: Soil, White: Air); "velocity" or "speed" maps particle advection velocity to the chosen colormap.',
        allowedValues: ['phase', 'velocity', 'speed'],
        defaultVal: 'phase'
    },
    'phaseParticleDiameter': {
        key: 'phaseParticleDiameter',
        label: 'Phase Particle Diameter',
        unit: 'm',
        category: 'Visualization & Rendering',
        shortDesc: 'Physical diameter for 3D billboard sphere rendering of phase particles (0 = Auto)',
        detailedDesc: 'Sets the physical spherical diameter in meters for instanced billboard rendering in WebGPU/WebGL. Set to 0 to auto-scale based on grid spacing dx / cbrt(ppc).',
        defaultVal: 0
    },
    'phaseParticleSize': {
        key: 'phaseParticleSize',
        label: 'Phase Particle Pixel Size',
        unit: 'px',
        category: 'Visualization & Rendering',
        shortDesc: 'Screen-space point size in pixels when rendered in point cloud mode',
        detailedDesc: 'Specifies the pixel radius for phase tracking particles when rendered using point primitives.',
        defaultVal: 4.0
    },
    'phaseParticleOpacity': {
        key: 'phaseParticleOpacity',
        label: 'Phase Particle Opacity',
        unit: 'fraction',
        category: 'Visualization & Rendering',
        shortDesc: 'Opacity (alpha) of rendered phase tracking particles [0.0 - 1.0]',
        detailedDesc: 'Controls visual transparency for phase tracking particles in the 3D viewport.',
        defaultVal: 1.0
    },
    'phaseParticleColormap': {
        key: 'phaseParticleColormap',
        label: 'Phase Particle Colormap',
        unit: 'colormap',
        category: 'Visualization & Rendering',
        shortDesc: 'Colormap for velocity scalar display on phase particles',
        detailedDesc: 'Colormap applied when phaseParticleQuantity is set to velocity or speed.',
        allowedValues: ['rainbow', 'rainbow-blended-white', 'turbo', 'viridis', 'plasma', 'inferno', 'coolwarm', 'grayscale'],
        defaultVal: 'rainbow'
    },
    'phaseParticleStride': {
        key: 'phaseParticleStride',
        label: 'Phase Particle Visual Stride',
        unit: 'count',
        category: 'Visualization & Rendering',
        shortDesc: 'Display subsampling stride for phase tracking particles (1 = all particles)',
        detailedDesc: 'Subsampling stride to reduce rendered particle count on low-power devices without altering the underlying physical simulation.',
        defaultVal: 1
    },
    'show_water_sleeve': {
        key: 'show_water_sleeve',
        label: 'Show Water Sleeve MPM',
        unit: 'bool',
        category: 'Visualization & Rendering',
        shortDesc: 'Toggle viewport rendering of the Lagrangian MPM water cavitation sleeve',
        detailedDesc: 'Enables or disables visual rendering of the near-field Tait water MPM particle sleeve in 3D viewports while preserving underlying multi-physics coupling.',
        defaultVal: true
    },
    'show_soil_mpm': {
        key: 'show_soil_mpm',
        label: 'Show Soil Scour MPM',
        unit: 'bool',
        category: 'Visualization & Rendering',
        shortDesc: 'Toggle viewport rendering of the geotechnical seabed MPM soil crater zone',
        detailedDesc: 'Enables or disables visual rendering of the seabed soil MPM particles in 3D viewports while preserving seabed soil dynamic resistance.',
        defaultVal: true
    },
    'seabed_mesh_type': {
        key: 'seabed_mesh_type',
        label: 'Seabed Foundation Discretization',
        unit: 'mode',
        category: 'Domain & Discretization',
        shortDesc: 'Discretization architecture for seabed sediment foundation',
        detailedDesc: 'Selects seabed representation: Pure_FV (Eulerian multiphase sediment, allows shockwave penetration into mudline), Hybrid_MPM_Crater_FEM_FarField (Lagrangian MPM soil in immediate crater scour zone tied to Hex8 FEM in far-field), Full_Domain_MPM (full width/depth MPM soil bed), Local_Crater_MPM (local crater MPM box without far-field FEM), or Pure_Hex8_FEM (pure solid element mesh).',
        allowedValues: ['Pure_FV', 'Hybrid_MPM_Crater_FEM_FarField', 'Full_Domain_MPM', 'Local_Crater_MPM', 'Pure_Hex8_FEM', 'Pure_MPM'],
        defaultVal: 'Hybrid_MPM_Crater_FEM_FarField'
    },
    'crater_bed_width': {
        key: 'crater_bed_width',
        label: 'Crater Zone MPM Bed Width',
        unit: 'm',
        category: 'Domain & Discretization',
        shortDesc: 'Lateral width/span of local seabed crater MPM zone centered under charge',
        detailedDesc: 'Horizontal side length (X and Y) of the local Lagrangian MPM soil box synthesized beneath the charge when seabed_mesh_type is set to Local_Crater_MPM or Hybrid_MPM_Crater_FEM_FarField.',
        defaultVal: 5.0
    },
    'crater_bed_depth': {
        key: 'crater_bed_depth',
        label: 'Crater Zone MPM Bed Depth',
        unit: 'm',
        category: 'Domain & Discretization',
        shortDesc: 'Vertical penetration depth of local seabed crater MPM zone below mudline',
        detailedDesc: 'Vertical depth below the seabed surface (seabed_surface_z) for the Lagrangian MPM soil box when seabed_mesh_type is set to Local_Crater_MPM or Hybrid_MPM_Crater_FEM_FarField.',
        defaultVal: 3.0
    },
    'nearfield_ppc': {
        key: 'nearfield_ppc',
        label: 'Near-Field Sleeve Particle Resolution (PPC)',
        unit: 'ppc',
        category: 'Domain & Discretization',
        shortDesc: 'Initial particle count per background cell in the near-field MPM water sleeve',
        detailedDesc: 'Number of material points per background Eulerian cell (typically 8 for 2x2x2 uniform Gauss points) seeded inside the near-field spherical water sleeve to resolve initial shock-cavitation physics and droplet splash.',
        defaultVal: 8
    },
    'seawater_material': {
        key: 'seawater_material',
        label: 'Seawater Constitutive Material (water)',
        unit: 'reference',
        category: 'Materials & Constitutive Models',
        shortDesc: 'Material node providing the Tait or Shock Hugoniot equation of state for seawater',
        detailedDesc: 'Assigns the water material model (e.g. Tait EOS with B=3.039e8 Pa, gamma=7.15, rho0=1025 kg/m^3) defining the compressible underwater fluid column.',
        defaultVal: ''
    },
    'water_material': {
        key: 'water_material',
        label: 'Water Fluid Material',
        unit: 'reference',
        category: 'Materials & Constitutive Models',
        shortDesc: 'Material identifier for underwater fluid',
        detailedDesc: 'Assigned water material defining the hydrodynamic equation of state.',
        defaultVal: ''
    },
    'seabed_foundation': {
        key: 'seabed_foundation',
        label: 'Seabed Geotechnical Material (seabed)',
        unit: 'reference',
        category: 'Materials & Constitutive Models',
        shortDesc: 'Material node defining soil/rock elastoplastic properties for the harbour seabed',
        detailedDesc: 'Assigns the soil material model (e.g. Mohr-Coulomb, Drucker-Prager, or elastic foundation) defining sediment beneath the water column.',
        defaultVal: ''
    },
    'soil_density': {
        key: 'soil_density',
        label: 'Seabed Soil / Rock Density',
        unit: 'kg/m³',
        category: 'Geotechnical & Seabed',
        shortDesc: 'Bulk mass density of the seabed foundation material',
        detailedDesc: 'Specifies the mass density rho (kg/m³) of the seabed soil, sediment, or bedrock layer below the mudline elevation. Governs geostatic overburden pressure, acoustic impedance Z = rho * c0, and inertia under shock loading.',
        defaultVal: 2000.0
    },
    'soil_friction_angle': {
        key: 'soil_friction_angle',
        label: 'Seabed Soil Friction Angle (φ)',
        unit: 'deg',
        category: 'Geotechnical & Seabed',
        shortDesc: 'Internal friction angle phi (degrees) of seabed geomaterial',
        detailedDesc: 'Governs frictional shear resistance in the Mohr-Coulomb and Drucker-Prager constitutive models: tau = c + sigma_n * tan(phi). Controls Jaky earth pressure ratio K0 = 1 - sin(phi) and crater slope stability.',
        defaultVal: 30.0
    },
    'soil_cohesion': {
        key: 'soil_cohesion',
        label: 'Seabed Soil Cohesion (c)',
        unit: 'Pa',
        category: 'Geotechnical & Seabed',
        shortDesc: 'Inherent cohesion c (Pa) of the seabed geomaterial',
        detailedDesc: 'Shear strength at zero normal effective stress in Mohr-Coulomb / Drucker-Prager plasticity: k_c = 6 * c * cos(phi) / (sqrt(3) * (3 - sin(phi))). Controls scour and plastic crater formation beneath explosive detonations.',
        defaultVal: 1.0e4
    },
    'soil_c0': {
        key: 'soil_c0',
        label: 'Seabed Reference Sound Speed (c₀)',
        unit: 'm/s',
        category: 'Geotechnical & Seabed',
        shortDesc: 'Reference bulk acoustic wave speed in the seabed foundation',
        detailedDesc: 'Longitudinal or bulk acoustic sound speed c0 (m/s) in the seabed rock or consolidated sediment. For basalt, c0 ≈ 4800 m/s; for sand/clay, c0 ≈ 1500–2500 m/s. Governs high-speed acoustic wave propagation into the seabed without fluid-speed artificial deceleration.',
        defaultVal: 2500.0
    },
    'seabed_c0': {
        key: 'seabed_c0',
        label: 'Seabed Acoustic Sound Speed (c₀)',
        unit: 'm/s',
        category: 'Geotechnical & Seabed',
        shortDesc: 'Reference acoustic sound speed in the seabed rock or soil bed',
        detailedDesc: 'Acoustic wave speed c0 (m/s) governing the characteristic impedance Z = rho0 * c0 and shock Hugoniot equation of state Us = c0 + s * Up in the seabed layer.',
        defaultVal: 2500.0
    },
    'soil_gamma': {
        key: 'soil_gamma',
        label: 'Seabed EOS Exponent (γ)',
        unit: 'exponent',
        category: 'Geotechnical & Seabed',
        shortDesc: 'Stiffened / Tait equation of state adiabatic exponent gamma for seabed',
        detailedDesc: 'Isentropic bulk stiffness exponent gamma for the seabed layer: p = B * ((rho / rho0)^gamma - 1) + p0, where B = (rho0 * c0^2) / gamma. Typically 3.0 to 4.5 for consolidated rock and geomaterials.',
        defaultVal: 4.0
    },
    'soil_s': {
        key: 'soil_s',
        label: 'Seabed Shock Hugoniot Slope (s)',
        unit: 'dimensionless',
        category: 'Geotechnical & Seabed',
        shortDesc: 'Linear shock velocity slope parameter s in Us = c0 + s * Up for seabed rock/soil',
        detailedDesc: 'Empirical slope coefficient s relating shock front velocity Us to particle velocity Up: Us = c0 + s * Up. For Basalt, s ≈ 1.35; for granite, s ≈ 1.40. Governs pressure jump under intense underwater blast impact.',
        defaultVal: 1.35
    },
    'soil_gruneisen': {
        key: 'soil_gruneisen',
        label: 'Seabed Grüneisen Ratio (Γ₀)',
        unit: 'dimensionless',
        category: 'Geotechnical & Seabed',
        shortDesc: 'Reference Grüneisen thermal coupling coefficient Gamma0 for seabed rock/soil',
        detailedDesc: 'Thermodynamic Grüneisen parameter Gamma0 coupling internal energy changes to pressure: p - p_H = Gamma * rho * (e - e_H). Controls thermal shock expansion in rock upon high-explosive detonation.',
        defaultVal: 1.45
    },
    'soil_p_cav': {
        key: 'soil_p_cav',
        label: 'Seabed Cavitation / Tensile Cutoff (P_cav)',
        unit: 'Pa',
        category: 'Geotechnical & Seabed',
        shortDesc: 'Tensile pressure cutoff / cavitation limit in the seabed foundation',
        detailedDesc: 'Minimum permissible hydrostatic pressure (tension is negative) in the seabed rock/sediment. Negative values represent cohesive tensile capacity (e.g. -18 MPa for basalt); zero or small negative values represent unbonded sand.',
        defaultVal: -1.0e5
    },
    'soil_eos_variant': {
        key: 'soil_eos_variant',
        label: 'Seabed EOS Formulation Variant',
        unit: 'variant',
        category: 'Geotechnical & Seabed',
        shortDesc: 'Equation of state formulation: 0 = Isentropic Tait, 1 = Caloric Grüneisen, 2 = Shock Hugoniot',
        detailedDesc: 'Selects the seabed volumetric equation of state: 0 = Isentropic modified Tait; 1 = Caloric Tait with thermal Grüneisen coupling; 2 = Shock Hugoniot Mie-Grüneisen (Us = c0 + s * Up), recommended for high-velocity underwater blast impact on rock and hard seabed.',
        allowedValues: ['Isentropic Tait (0)', 'Caloric Grüneisen (1)', 'Shock Hugoniot (2)'],
        defaultVal: 0
    },
    'dp_cohesion': {
        key: 'dp_cohesion',
        label: 'Drucker-Prager Cohesion (k_c)',
        unit: 'Pa',
        category: 'Geotechnical & Seabed',
        shortDesc: 'Drucker-Prager cohesion parameter matching Mohr-Coulomb shear strength',
        detailedDesc: 'Yield surface cohesion intercept in sqrt(J2) - alpha * I1 - k_c = 0. Derived from plane strain or triaxial compression match to Mohr-Coulomb c and phi.',
        defaultVal: 1.0e4
    },
    'dp_friction_angle': {
        key: 'dp_friction_angle',
        label: 'Drucker-Prager Friction Angle (φ)',
        unit: 'deg',
        category: 'Geotechnical & Seabed',
        shortDesc: 'Internal friction angle phi for Drucker-Prager conical yield surface',
        detailedDesc: 'Pressure sensitivity parameter alpha = 2 * sin(phi) / (sqrt(3) * (3 - sin(phi))) in the Drucker-Prager yield criterion sqrt(J2) = alpha * I1 + k_c.',
        defaultVal: 30.0
    },
    'dp_dilatancy_angle': {
        key: 'dp_dilatancy_angle',
        label: 'Drucker-Prager Dilatancy Angle (ψ)',
        unit: 'deg',
        category: 'Geotechnical & Seabed',
        shortDesc: 'Plastic potential dilatancy angle psi governing volumetric plastic strain',
        detailedDesc: 'Controls non-associative plastic flow. When psi < phi, volumetric expansion during shear is restrained, preventing unrealistic plastic volume inflation in confined geomaterials.',
        defaultVal: 0.0
    },
    'dp_tensile_cutoff': {
        key: 'dp_tensile_cutoff',
        label: 'Drucker-Prager Tensile Cutoff',
        unit: 'Pa',
        category: 'Geotechnical & Seabed',
        shortDesc: 'Maximum hydrostatic tensile stress cutoff sigma_t',
        detailedDesc: 'Truncates the Drucker-Prager yield cone apex at mean stress I1 / 3 = sigma_t, preventing geomaterials from sustaining unphysical tensile stresses.',
        defaultVal: 0.0
    },
    'dp_hardening_modulus': {
        key: 'dp_hardening_modulus',
        label: 'Drucker-Prager Hardening Modulus (H)',
        unit: 'Pa',
        category: 'Geotechnical & Seabed',
        shortDesc: 'Isotropic plastic hardening / softening modulus H',
        detailedDesc: 'Governs yield surface expansion or contraction as equivalent plastic strain accumulates: delta_kc = H * delta_eps_p.',
        defaultVal: 0.0
    },
    'friction_angle': {
        key: 'friction_angle',
        label: 'Internal Friction Angle (φ)',
        unit: 'deg',
        category: 'Materials & Constitutive Models',
        shortDesc: 'Friction angle for Mohr-Coulomb, Drucker-Prager, and granular constitutive models',
        detailedDesc: 'Angle of internal friction phi (degrees) determining pressure-dependent shear capacity in geomaterials and soils.',
        defaultVal: 30.0
    },
    'cohesion': {
        key: 'cohesion',
        label: 'Material Cohesion (c)',
        unit: 'Pa',
        category: 'Materials & Constitutive Models',
        shortDesc: 'Cohesion strength intercept for geomaterial constitutive models',
        detailedDesc: 'Shear strength under zero normal confining stress in Mohr-Coulomb and Drucker-Prager plasticity.',
        defaultVal: 1.0e4
    },
    'dilation_angle': {
        key: 'dilation_angle',
        label: 'Dilatancy Angle (ψ)',
        unit: 'deg',
        category: 'Materials & Constitutive Models',
        shortDesc: 'Dilatancy angle psi for non-associative plastic flow',
        detailedDesc: 'Governs volumetric plastic straining rate during shear. Non-associative flow (psi < phi) accurately models dense sand and rock dilation.',
        defaultVal: 0.0
    },
    'tensile_cutoff': {
        key: 'tensile_cutoff',
        label: 'Tensile Strength Cutoff',
        unit: 'Pa',
        category: 'Materials & Constitutive Models',
        shortDesc: 'Maximum sustainable tensile stress before spalling / cracking',
        detailedDesc: 'Limits hydrostatic tension in geomaterials and brittle solids. Exceedance caps principal tensile stress and initiates damage.',
        defaultVal: 0.0
    },
    'ideal_R': {
        key: 'ideal_R',
        label: 'Specific Gas Constant (R)',
        unit: 'J/(kg·K)',
        category: 'Equations of State (EOS)',
        shortDesc: 'Ideal gas constant R = R_u / M linking pressure, density, and temperature',
        detailedDesc: 'Specific gas constant R (J/(kg·K)) in p = ρ · R · T and internal energy e = c_v · T = R · T / (γ - 1). Air ≈ 287.058 J/(kg·K), Helium ≈ 2077.1 J/(kg·K), Hydrogen ≈ 4124.2 J/(kg·K).',
        defaultVal: 287.058
    },
    'rht_f_el_c': {
        key: 'rht_f_el_c',
        label: 'RHT Elastic Limit Ratio (g_c* = f_el / f_c)',
        unit: 'ratio',
        category: 'Concrete RHT Model',
        shortDesc: 'Elastic-to-failure compressive strength ratio in RHT pre-hardening envelope',
        detailedDesc: 'Dimensionless ratio f_el / f_c (typically 0.50–0.60) defining onset of plastic strain hardening inside the Riedel-Hiermaier-Thoma (RHT) triaxial failure surface before peak compressive strength is reached.',
        defaultVal: 0.53
    },
    'cs_C': {
        key: 'cs_C',
        label: 'Cowper-Symonds Rate Constant (C)',
        unit: '1/s',
        category: 'Elastoplasticity & Strain Rate',
        shortDesc: 'Strain-rate scaling constant C (*MAT_024) in dynamic yield factor 1 + (ε̇_p / C)^(1/P)',
        detailedDesc: 'Cowper-Symonds rate sensitivity parameter C (1/s) governing dynamic yield amplification σ_d / σ_y = 1 + (ε̇_p / C)^(1/P). Set C ≤ 0 to disable rate sensitivity for quasi-static Hypoelastic J2 runs.',
        defaultVal: 0.0
    },
    'cs_P': {
        key: 'cs_P',
        label: 'Cowper-Symonds Exponent (P)',
        unit: '-',
        category: 'Elastoplasticity & Strain Rate',
        shortDesc: 'Strain-rate hardening exponent P (*MAT_024) in dynamic yield factor 1 + (ε̇_p / C)^(1/P)',
        detailedDesc: 'Cowper-Symonds inverse exponent P controlling curvature of yield amplification with equivalent plastic strain rate ε̇_p. Classic mild steel calibration: C = 40.4 1/s, P = 5.0; aluminum alloys: C = 6500 1/s, P = 4.0.',
        defaultVal: 5.0
    },
    'cap_X0': {
        key: 'cap_X0',
        label: 'Initial Cap Preconsolidation (X₀)',
        unit: 'Pa',
        category: 'Geotechnical & Seabed',
        shortDesc: 'Initial hydrostatic pressure intercept X₀ on the DiMaggio-Sandler elliptical cap (*MAT_025)',
        detailedDesc: 'Mean compressive pressure X₀ (Pa) separating elastic volumetric response from plastic pore collapse / compaction along the elliptical cap surface.',
        defaultVal: 1.0e5
    },
    'cap_W': {
        key: 'cap_W',
        label: 'Maximum Volumetric Compaction (W)',
        unit: 'strain',
        category: 'Geotechnical & Seabed',
        shortDesc: 'Asymptotic maximum plastic volumetric compaction strain W in ε_v^p = W · (1 - exp(-D₁·ΔX - D₂·ΔX²))',
        detailedDesc: 'Maximum locked plastic volumetric strain capacity W (dimensionless porosity collapse fraction, e.g. 0.10–0.45 for soils and porous rocks) at complete pore closure (*MAT_025).',
        defaultVal: 0.20
    },
    'cap_D1': {
        key: 'cap_D1',
        label: 'Cap Linear Hardening (D₁)',
        unit: '1/Pa',
        category: 'Geotechnical & Seabed',
        shortDesc: 'Linear exponential compaction coefficient D₁ controlling cap hardening stiffness',
        detailedDesc: 'First coefficient D₁ (1/Pa) in the DiMaggio-Sandler cap hardening law ε_v^p(X) = W · (1 - exp(-D₁·(X - X₀) - D₂·(X - X₀)²)).',
        defaultVal: 5.0e-7
    },
    'cap_D2': {
        key: 'cap_D2',
        label: 'Cap Quadratic Hardening (D₂)',
        unit: '1/Pa²',
        category: 'Geotechnical & Seabed',
        shortDesc: 'Quadratic compaction stiffening coefficient D₂ in the DiMaggio-Sandler cap law',
        detailedDesc: 'Second-order coefficient D₂ (1/Pa²) accelerating cap expansion X(ε_v^p) at high overburden or shock compression pressures (*MAT_025).',
        defaultVal: 1.0e-13
    },
    'cap_R': {
        key: 'cap_R',
        label: 'Cap Ellipticity Ratio (R)',
        unit: 'ratio',
        category: 'Geotechnical & Seabed',
        shortDesc: 'Ratio R of semi-major (p) to semi-minor (√J₂) axes of the elliptical cap (*MAT_025)',
        detailedDesc: 'Controls the shape aspect ratio R of the elliptical volumetric compaction cap intersecting the Drucker-Prager failure cone at (p_a, √J₂). Larger R produces steeper shear-induced compaction.',
        defaultVal: 2.5
    },
    'jh2_sigma_hel': {
        key: 'jh2_sigma_hel',
        label: 'JH-2 Deviatoric HEL Stress (σ_HEL)',
        unit: 'Pa',
        category: 'Ceramics & Brittle Armor (JH-2)',
        shortDesc: 'Equivalent von Mises stress σ_HEL at the Hugoniot Elastic Limit (*MAT_110)',
        detailedDesc: 'Reference deviatoric strength σ_HEL (Pa) used to normalize intact and fractured JH-2 failure envelopes: σ* = σ_i / σ_HEL = A · (P* + T*)^N · (1 + C · ln(ε̇*)).',
        defaultVal: 9.08e9
    },
    'jh2_p_hel': {
        key: 'jh2_p_hel',
        label: 'JH-2 Hydrostatic HEL Pressure (P_HEL)',
        unit: 'Pa',
        category: 'Ceramics & Brittle Armor (JH-2)',
        shortDesc: 'Hydrostatic pressure P_HEL at the Hugoniot Elastic Limit (*MAT_110)',
        detailedDesc: 'Normalizing mean pressure P_HEL (Pa) defining dimensionless pressure P* = p / P_HEL and dimensionless spall threshold T* = T_max / P_HEL in the JH-2 ceramic strength law.',
        defaultVal: 5.65e9
    },
    'jh2_t_max': {
        key: 'jh2_t_max',
        label: 'JH-2 Hydrostatic Tensile Limit (T)',
        unit: 'Pa',
        category: 'Ceramics & Brittle Armor (JH-2)',
        shortDesc: 'Maximum hydrostatic tensile strength T_max sustained before brittle spall damage',
        detailedDesc: 'Intact hydrostatic spall tension limit T_max (Pa) in JH-2 (*MAT_110); degrades continuously as T_eff = T_max · (1 - D) with accumulated brittle damage D ∈ [0, 1].',
        defaultVal: 0.37e9
    },
    'jh2_A': {
        key: 'jh2_A',
        label: 'JH-2 Intact Strength Coefficient (A)',
        unit: '-',
        category: 'Ceramics & Brittle Armor (JH-2)',
        shortDesc: 'Normalized intact deviatoric strength coefficient A at P* = 1',
        detailedDesc: 'Dimensionless intact ceramic strength factor A in σ*_i = A · (P* + T*)^N · (1 + C · ln(ε̇*)) for *MAT_110.',
        defaultVal: 0.96
    },
    'jh2_N': {
        key: 'jh2_N',
        label: 'JH-2 Intact Pressure Exponent (N)',
        unit: '-',
        category: 'Ceramics & Brittle Armor (JH-2)',
        shortDesc: 'Pressure-hardening exponent N for intact ceramic yield strength',
        detailedDesc: 'Power-law pressure exponent N governing confining pressure strengthening of uncracked ceramic in JH-2.',
        defaultVal: 0.65
    },
    'jh2_B': {
        key: 'jh2_B',
        label: 'JH-2 Fractured Strength Coefficient (B)',
        unit: '-',
        category: 'Ceramics & Brittle Armor (JH-2)',
        shortDesc: 'Normalized comminuted/fractured ceramic strength coefficient B',
        detailedDesc: 'Dimensionless residual strength coefficient B for fully damaged (D = 1) ceramic rubble in σ*_f = B · (P*)^M · (1 + C · ln(ε̇*)).',
        defaultVal: 0.35
    },
    'jh2_M': {
        key: 'jh2_M',
        label: 'JH-2 Fractured Pressure Exponent (M)',
        unit: '-',
        category: 'Ceramics & Brittle Armor (JH-2)',
        shortDesc: 'Pressure-friction exponent M for damaged ceramic rubble',
        detailedDesc: 'Exponent M governing pressure dependence of comminuted ceramic rubble shear resistance in JH-2.',
        defaultVal: 1.00
    },
    'jh2_C': {
        key: 'jh2_C',
        label: 'JH-2 Strain-Rate Coefficient (C)',
        unit: '-',
        category: 'Ceramics & Brittle Armor (JH-2)',
        shortDesc: 'Logarithmic strain-rate strengthening factor C in (1 + C · ln(ε̇_p))',
        detailedDesc: 'Dimensionless strain-rate sensitivity constant C amplifying intact and fractured ceramic strength under hypervelocity ballistic impact.',
        defaultVal: 0.009
    },
    'jh2_D1': {
        key: 'jh2_D1',
        label: 'JH-2 Damage Fracture Constant (D₁)',
        unit: '-',
        category: 'Ceramics & Brittle Armor (JH-2)',
        shortDesc: 'First Johnson-Holmquist fracture strain coefficient D₁ in ε_f^p = D₁ · (P* + T*)^D₂',
        detailedDesc: 'Controls overall plastic strain capacity prior to complete comminution (D = 1) in JH-2 damage accumulation D = Σ Δε_p / ε_f^p.',
        defaultVal: 0.48
    },
    'jh2_D2': {
        key: 'jh2_D2',
        label: 'JH-2 Damage Pressure Exponent (D₂)',
        unit: '-',
        category: 'Ceramics & Brittle Armor (JH-2)',
        shortDesc: 'Confining-pressure ductility exponent D₂ in ε_f^p = D₁ · (P* + T*)^D₂',
        detailedDesc: 'Exponent D₂ controlling suppression of brittle microcracking under high confining pressure P* in JH-2.',
        defaultVal: 0.48
    },
    'jh2_K1': {
        key: 'jh2_K1',
        label: 'JH-2 Polynomial EOS Bulk Modulus (K₁)',
        unit: 'Pa',
        category: 'Ceramics & Brittle Armor (JH-2)',
        shortDesc: 'Linear elastic bulk modulus K₁ (Pa) in JH-2 cubic polynomial EOS',
        detailedDesc: 'Initial bulk modulus K₁ (Pa) in P_EOS = K₁·μ + K₂·μ² + K₃·μ³ where μ = ρ/ρ₀ - 1 = 1/J - 1 (*MAT_110).',
        defaultVal: 220.0e9
    },
    'jh2_K2': {
        key: 'jh2_K2',
        label: 'JH-2 Polynomial EOS Quadratic (K₂)',
        unit: 'Pa',
        category: 'Ceramics & Brittle Armor (JH-2)',
        shortDesc: 'Quadratic volumetric stiffening/phase-transition coefficient K₂ (Pa)',
        detailedDesc: 'Second-order volumetric EOS coefficient K₂ (Pa) multiplying μ² in compression (negative values model polymorphic phase collapse, e.g. B₄C).',
        defaultVal: 361.0e9
    },
    'jh2_K3': {
        key: 'jh2_K3',
        label: 'JH-2 Polynomial EOS Cubic (K₃)',
        unit: 'Pa',
        category: 'Ceramics & Brittle Armor (JH-2)',
        shortDesc: 'Cubic high-pressure stiffening coefficient K₃ (Pa)',
        detailedDesc: 'Third-order volumetric EOS coefficient K₃ (Pa) multiplying μ³ at multi-megabar shock compression.',
        defaultVal: 0.0
    },
    'jh2_beta': {
        key: 'jh2_beta',
        label: 'JH-2 Bulking Energy Conversion Fraction (β)',
        unit: '0–1',
        category: 'Ceramics & Brittle Armor (JH-2)',
        shortDesc: 'Fraction β ∈ [0, 1] of lost elastic shear energy converted into dilatational bulking pressure ΔP',
        detailedDesc: 'Converts incremental elastic deviatoric strain energy released during brittle damage softening into irreversible hydrostatic bulking pressure ΔP inside confined ceramic armor.',
        defaultVal: 1.0
    },
    'hb_sigma_ci': {
        key: 'hb_sigma_ci',
        label: 'Hoek-Brown Intact Rock UCS (σ_ci)',
        unit: 'Pa',
        category: 'Geotechnical & Seabed',
        shortDesc: 'Uniaxial compressive strength σ_ci (Pa) of intact unjointed rock blocks',
        detailedDesc: 'Reference intact rock compressive strength σ_ci (Pa) in the Generalized Hoek-Brown criterion σ₁ = σ₃ + σ_ci · (m_b · σ₃ / σ_ci + s)^a.',
        defaultVal: 200.0e6
    },
    'hb_mi': {
        key: 'hb_mi',
        label: 'Hoek-Brown Intact Petrographic Constant (m_i)',
        unit: '-',
        category: 'Geotechnical & Seabed',
        shortDesc: 'Intact rock frictional constant m_i (~5 shale, ~10 limestone, ~17 sandstone, ~25 basalt, ~32 granite)',
        detailedDesc: 'Lithological parameter m_i controlling slope and curvature of the intact rock failure envelope before joint-mass downscaling.',
        defaultVal: 32.0
    },
    'hb_gsi': {
        key: 'hb_gsi',
        label: 'Geological Strength Index (GSI)',
        unit: '5–100',
        category: 'Geotechnical & Seabed',
        shortDesc: 'Rock mass interlocking & discontinuity rating GSI (100 = intact rock core; lower = jointed)',
        detailedDesc: 'Hoek-Carranza-Torres-Corkum (2002) index GSI ∈ [5, 100] downscaling rock mass parameters m_b, s, and exponent a from intact core properties.',
        defaultVal: 90.0
    },
    'hb_D': {
        key: 'hb_D',
        label: 'Hoek-Brown Blast Disturbance Factor (D)',
        unit: '0–1',
        category: 'Geotechnical & Seabed',
        shortDesc: 'Initial rock-mass blast/excavation disturbance factor D ∈ [0, 1] (0 = undisturbed)',
        detailedDesc: 'Damage disturbance factor D (0 for undisturbed in-situ rock mass to 1 for heavily blasted quarry rock) modulating m_b and s decay.',
        defaultVal: 0.0
    },
    'foam_plateau_stress': {
        key: 'foam_plateau_stress',
        label: 'Crushable Foam Plateau Stress (σ_p)',
        unit: 'Pa',
        category: 'Cellular Foams & Energy Absorbers',
        shortDesc: 'Constant cell-wall collapse plateau stress σ_p (Pa) prior to densification (*MAT_063)',
        detailedDesc: 'Characteristic yield stress σ_p (Pa) at which metallic, polymeric, or honeycomb cells buckle under compression with near-constant energy absorption.',
        defaultVal: 1.9e6
    },
    'foam_densification_strain': {
        key: 'foam_densification_strain',
        label: 'Foam Densification Strain (ε_D)',
        unit: 'strain',
        category: 'Cellular Foams & Energy Absorbers',
        shortDesc: 'Compressive volumetric strain ε_D at which all voids collapse and solid cell walls lock up',
        detailedDesc: 'Threshold compressive volumetric strain ε_D (e.g. 0.50–0.85) beyond which plateau stiffness rises sharply due to cell-wall impingement lock-up.',
        defaultVal: 0.65
    },
    'foam_alpha': {
        key: 'foam_alpha',
        label: 'Deshpande-Fleck Yield Shape Factor (α)',
        unit: '-',
        category: 'Cellular Foams & Energy Absorbers',
        shortDesc: 'Shape factor α = 3·√((1 - 2·ν_p)/(2·(1 + ν_p))) relating shear to hydrostatic foam yield',
        detailedDesc: 'Governs the elliptical yield surface ratio σ_eq² + α²·σ_m² = (1 + (α/3)²)·σ_y² in Deshpande-Fleck foam plasticity (α ≈ 2.121 corresponds to plastic Poisson ratio ν_p = 0).',
        defaultVal: 2.121
    },
    'foam_hardening': {
        key: 'foam_hardening',
        label: 'Foam Post-Plateau Hardening Modulus',
        unit: 'Pa',
        category: 'Cellular Foams & Energy Absorbers',
        shortDesc: 'Linear tangent hardening slope E_t (Pa) prior to asymptotic lock-up stiffening',
        detailedDesc: 'Controls gentle upward slope of the foam stress-strain plateau prior to exponential/hyperbolic densification near ε_D.',
        defaultVal: 0.8e6
    },
    'sg_Y0': {
        key: 'sg_Y0',
        label: 'Steinberg-Guinan Initial Yield Stress (Y₀)',
        unit: 'Pa',
        category: 'High-Rate Metals (Steinberg-Guinan)',
        shortDesc: 'Initial high-strain-rate yield stress Y₀ (Pa) at ambient temperature and zero pressure (*MAT_011)',
        detailedDesc: 'Base yield strength Y₀ (Pa) in the Steinberg-Guinan constitutive model (1980) for shockwave metal plasticity.',
        defaultVal: 0.12e9
    },
    'sg_Ymax': {
        key: 'sg_Ymax',
        label: 'Steinberg-Guinan Saturation Yield (Y_max)',
        unit: 'Pa',
        category: 'High-Rate Metals (Steinberg-Guinan)',
        shortDesc: 'Work-hardening saturation cap Y_max (Pa) capping Y₀·(1 + β·ε_p)^n',
        detailedDesc: 'Maximum work-hardened flow stress Y_max (Pa) before pressure hardening G(P)/G₀ and thermal softening G(T)/G₀ scaling in *MAT_011.',
        defaultVal: 0.64e9
    },
    'sg_beta': {
        key: 'sg_beta',
        label: 'Steinberg-Guinan Work-Hardening Factor (β)',
        unit: '-',
        category: 'High-Rate Metals (Steinberg-Guinan)',
        shortDesc: 'Dimensionless work-hardening multiplier β in (1 + β · ε_p)^n',
        detailedDesc: 'Controls how rapidly plastic strain ε_p drives metal strength from Y₀ toward saturation cap Y_max under Taylor impact and shaped-charge liner collapse.',
        defaultVal: 36.0
    },
    'sg_n': {
        key: 'sg_n',
        label: 'Steinberg-Guinan Hardening Exponent (n)',
        unit: '-',
        category: 'High-Rate Metals (Steinberg-Guinan)',
        shortDesc: 'Power-law strain-hardening exponent n in (1 + β · ε_p)^n',
        detailedDesc: 'Exponent n shaping work-hardening curvature between Y₀ and Y_max in Steinberg-Guinan (*MAT_011).',
        defaultVal: 0.45
    },
    'sg_bp': {
        key: 'sg_bp',
        label: 'Steinberg-Guinan Pressure Derivative (G\'_p / G₀)',
        unit: '1/Pa',
        category: 'High-Rate Metals (Steinberg-Guinan)',
        shortDesc: 'Normalized pressure derivative of shear modulus b_p = (1/G₀)·(∂G/∂p) in 1/Pa (*MAT_011)',
        detailedDesc: 'Multiplies compression pressure p · J^(1/3) in the Steinberg-Guinan shear modulus and yield pressure-hardening term (typically 1.0e-11 to 6.5e-11 Pa⁻¹ for metals).',
        defaultVal: 2.8e-11
    },
    'sg_bT': {
        key: 'sg_bT',
        label: 'Steinberg-Guinan Thermal Derivative (-G\'_T / G₀)',
        unit: '1/K',
        category: 'High-Rate Metals (Steinberg-Guinan)',
        shortDesc: 'Normalized thermal softening rate b_T = -(1/G₀)·(∂G/∂T) in 1/K (*MAT_011)',
        detailedDesc: 'Reduces shear modulus and flow stress linearly with temperature rise (T - T₀), driving thermal softening toward zero shear strength at Lindemann melt temperature T_melt (typically 1.3e-4 to 6.5e-4 K⁻¹).',
        defaultVal: 3.8e-4
    },

    // --- 3D Meshless ALE-Riemann SPH (SPHDomain3D & SPHObject3D) ---
    'kernel_type': {
        key: 'kernel_type',
        label: 'SPH Smoothing Kernel W(r, h)',
        category: 'SPH Meshless Numerics',
        shortDesc: 'Compact-support radial smoothing kernel function (Wendland C2, Cubic Spline, or Wendland C4)',
        detailedDesc: 'Selects the radial smoothing kernel W(|x_i - x_j|, h) with compact support R_cut = 2·h. Wendland C2 (default, positive Fourier transform) completely eliminates the tensile pairing / clumping instability at arbitrary neighbor densities; Cubic Spline provides classic Monaghan B-spline compact support; Wendland C4 delivers higher-order smoothness at slightly higher arithmetic cost.',
        allowedValues: ['Wendland C2', 'Cubic Spline', 'Wendland C4'],
        defaultVal: 'Wendland C2',
        solverScope: 'SPH'
    },
    'gradient_correction': {
        key: 'gradient_correction',
        label: 'Kernel Gradient Correction (L_i⁻¹)',
        category: 'SPH Meshless Numerics',
        shortDesc: '1st-order reproducing renormalization matrix for exact linear consistency near free surfaces',
        detailedDesc: 'Selects kernel gradient renormalization: Randles-Libersky (default) inverts the 3×3 moment tensor M_i = Σ_j V_j · (x_j - x_i) ⊗ ∇W_ij with condition-number safeguard so corrected gradients L_i⁻¹ · ∇W_ij reproduce linear fields exactly up to truncated free surfaces and shock fronts; None uses raw antisymmetric kernel gradients ∇W_ij.',
        allowedValues: ['Randles-Libersky', 'None'],
        defaultVal: 'Randles-Libersky',
        solverScope: 'SPH'
    },
    'time_integrator': {
        key: 'time_integrator',
        label: 'Temporal Integration Scheme',
        category: 'SPH Meshless Numerics',
        shortDesc: '2nd-order Symplectic Leapfrog, 2nd-order SSP-RK2, or 3rd-order SSP-RK3 time marching',
        detailedDesc: 'Selects the explicit O(Δt²) or O(Δt³) time integration scheme (Directive 14 compliant): Symplectic Leapfrog (Kick-Drift-Kick staggered symplectic integrator with single-pass GPU throughput and Hamiltonian phase preservation), SSP-RK2 (2-stage Strong Stability Preserving Heun Runge-Kutta), or SSP-RK3 (3-stage Shu-Osher TVD Runge-Kutta for ultra-sharp Riemann shock fronts).',
        allowedValues: ['Symplectic Leapfrog', 'SSP-RK2', 'SSP-RK3'],
        defaultVal: 'Symplectic Leapfrog',
        solverScope: 'SPH'
    },
    'ale_mode': {
        key: 'ale_mode',
        label: 'ALE Particle Kinematics Mode',
        category: 'SPH Meshless Numerics',
        shortDesc: 'Arbitrary Lagrangian-Eulerian transport frame (ALE Shift, Lagrangian, Eulerian, or Total Lagrangian TL-SPH)',
        detailedDesc: 'Controls the frame velocity v_frame of SPH integration points: ALE Shift (Vila 1999 / Oger 2016 particle-shifting regularization v_frame = v + δv_shift with conservative ALE advection fluxes to prevent tensile voids and anisotropic clustering), Lagrangian (pure material motion v_frame = v with zero advection flux), Eulerian (fixed spatial quadrature points v_frame = 0 with full Riemann advection), or Total Lagrangian (TL-SPH) (reference-configuration deformation gradient F = Σ_j V0_j · (x_j - x_i) ⊗ ∇₀W_ij eliminating tensile instability in intact solids).',
        allowedValues: ['ALE Shift', 'Lagrangian', 'Eulerian', 'Total Lagrangian (TL-SPH)'],
        defaultVal: 'ALE Shift',
        solverScope: 'SPH'
    },
    'ale_mode_override': {
        key: 'ale_mode_override',
        label: 'Per-Body Kinematics Override',
        category: 'SPH Meshless Numerics',
        shortDesc: 'Per-object override of the domain ALE / Total-Lagrangian kinematics mode',
        detailedDesc: 'Allows hybrid multi-physics coupling within a single SPH simulation: set Inherit to follow SPHDomain3D ale_mode, or override individual bodies (for example Total Lagrangian (TL-SPH) on an elastoplastic metal casing paired with ALE Shift on an internal JWL/CREST explosive charge and surrounding Tait water).',
        allowedValues: ['Inherit', 'ALE Shift', 'Lagrangian', 'Eulerian', 'Total Lagrangian (TL-SPH)'],
        defaultVal: 'Inherit',
        solverScope: 'SPH'
    },
    'particle_spacing': {
        key: 'particle_spacing',
        label: 'Direct Particle Spacing (Δx_p) [0 = From PPC]',
        unit: 'm',
        category: 'SPH Discretization & Smoothing',
        shortDesc: 'Explicit initial inter-particle spacing Δx_p in meters (0 = derive from cell_size / cbrt(ppc))',
        detailedDesc: 'Directly sets initial inter-particle spacing Δx_p (meters) for purely meshless SPH models without requiring a background DomainMesh3D node. When set to 0.0, spacing is derived from connected DomainMesh3D cell_size / cbrt(ppc) (or 0.02 m / cbrt(ppc) when no mesh node is present). Initial particle volume is V_p = Δx_p³ and initial smoothing length is h₀ = h_factor · Δx_p.',
        defaultVal: 0.0,
        solverScope: 'SPH'
    },
    'h_factor': {
        key: 'h_factor',
        label: 'Smoothing Length Factor (η = h / Δx_p)',
        unit: 'dim',
        category: 'SPH Discretization & Smoothing',
        shortDesc: 'Dimensionless ratio η relating smoothing length h = η · (m / ρ)^(1/3) to local particle spacing',
        detailedDesc: 'Controls kernel overlap and neighbor count N_ngb ≈ (4π/3)·(2·η)³ (~73 neighbors in 3D at η = 1.30). Recommended range: 1.20–1.50. Values below 1.10 cause quadrature noise; values above 1.60 increase O(N_ngb) GPU cost and over-smooth thin shear bands.',
        defaultVal: 1.30,
        solverScope: 'SPH'
    },
    'h_min_ratio': {
        key: 'h_min_ratio',
        label: 'Minimum Smoothing Ratio (h_min / h₀)',
        unit: 'dim',
        category: 'SPH Discretization & Smoothing',
        shortDesc: 'Lower clamp on adaptive smoothing length h / h₀ under extreme shock compression',
        detailedDesc: 'Clamps the adaptive smoothing length floor h ≥ h_min_ratio · h₀ during intense shock compression (ρ >> ρ₀) to prevent CFL timestep collapse while maintaining compact neighbor stencils.',
        defaultVal: 0.25,
        solverScope: 'SPH'
    },
    'h_max_ratio': {
        key: 'h_max_ratio',
        label: 'Maximum Smoothing Ratio (h_max / h₀)',
        unit: 'dim',
        category: 'SPH Discretization & Smoothing',
        shortDesc: 'Upper clamp on adaptive smoothing length h / h₀ during free-air detonation gas expansion',
        detailedDesc: 'Bounds the adaptive smoothing length ceiling h ≤ h_max_ratio · h₀ (default 16.0, allowing up to 4096× volumetric gas expansion) so expanding JWL/Davis detonation products retain compact neighbor connectivity without unbounded octree search radii.',
        defaultVal: 16.0,
        solverScope: 'SPH'
    },
    'ale_shift_coeff': {
        key: 'ale_shift_coeff',
        label: 'ALE Particle Shifting Coefficient (C_shift)',
        unit: 'dim',
        category: 'SPH Meshless Numerics',
        shortDesc: 'Fickian particle-shifting regularization gain in ALE Shift mode (typically 0.02–0.10)',
        detailedDesc: 'Controls the magnitude of conservative Fickian particle shifting δr_i = -C_shift · h_i² · ∇C_i (projected tangentially at free surfaces via Lind et al. 2012 normal detection) to maintain isotropic particle distributions without violating mass, momentum, or energy conservation.',
        defaultVal: 0.05,
        solverScope: 'SPH'
    },
    'gamma_stab': {
        key: 'gamma_stab',
        label: 'Multi-Phase Gamma-Riemann Stabilization (γ_stab)',
        unit: 'dim',
        category: 'SPH Riemann & Shock Capturing',
        shortDesc: 'Impedance-weighted interface Riemann dissipation factor across high-density-ratio contacts (1000:1)',
        detailedDesc: 'Scales the acoustic impedance-weighted HLLC star-state stabilization across multi-material interfaces (e.g. JWL detonation gas against steel casing or water against air at 1000:1 density ratios). Default 1.0 gives full Godunov-SPH upwind dissipation; reduce toward 0.5 for low-Mach shear flows.',
        defaultVal: 1.0,
        solverScope: 'SPH'
    },
    'av_alpha': {
        key: 'av_alpha',
        label: 'Monaghan Artificial Viscosity Linear α',
        unit: 'dim',
        category: 'SPH Riemann & Shock Capturing',
        shortDesc: 'Linear bulk/shear shock viscosity coefficient α (active in Monaghan AV mode)',
        detailedDesc: 'Linear acoustic dissipation term Π_ij ~ -α · c_bar · μ_ij / ρ_bar in Monaghan-Gingold artificial viscosity for approaching particle pairs (v_ij · r_ij < 0). Typical range: 0.5–1.5.',
        defaultVal: 1.0,
        solverScope: 'SPH'
    },
    'av_beta': {
        key: 'av_beta',
        label: 'Monaghan Artificial Viscosity Quadratic β',
        unit: 'dim',
        category: 'SPH Riemann & Shock Capturing',
        shortDesc: 'Von Neumann-Richtmyer quadratic shock viscosity coefficient β (active in Monaghan AV mode)',
        detailedDesc: 'Quadratic high-Mach dissipation term Π_ij ~ β · μ_ij² / ρ_bar preventing particle interpenetration across strong shock fronts in Monaghan AV mode. Typical value: 2.0.',
        defaultVal: 2.0,
        solverScope: 'SPH'
    },
    'contact_friction': {
        key: 'contact_friction',
        label: 'Inter-Body Coulomb Friction (μ)',
        unit: 'dim',
        category: 'SPH Multi-Body Contact & Thermal',
        shortDesc: 'Coulomb sliding friction coefficient μ between distinct SPH bodies and velocity groups',
        detailedDesc: 'Dimensionless Coulomb friction coefficient bounding tangential contact traction |τ_t| ≤ μ · σ_n across distinct SPH bodies (different velocity_group / unbonded object IDs).',
        defaultVal: 0.20,
        solverScope: 'SPH'
    },
    'contact_stiffness': {
        key: 'contact_stiffness',
        label: 'Contact Repulsion Stiffness Scale',
        unit: 'dim',
        category: 'SPH Multi-Body Contact & Thermal',
        shortDesc: 'Normalized impedance-matched normal contact stiffness multiplier between distinct bodies',
        detailedDesc: 'Scales the acoustic-impedance normal non-penetration impulse between distinct unbonded SPH objects and rigid walls (1.0 = exact harmonic impedance match).',
        defaultVal: 1.0,
        solverScope: 'SPH'
    },
    'thermal_diffusivity': {
        key: 'thermal_diffusivity',
        label: 'Thermal Diffusivity (κ = k / (ρ·C_p))',
        unit: 'm²/s',
        category: 'SPH Multi-Body Contact & Thermal',
        shortDesc: 'Brookshaw Laplacian Fourier thermal diffusivity when thermal conduction is enabled',
        detailedDesc: 'Isotropic thermal diffusivity κ (m²/s) used in the particle-pairwise Brookshaw second-derivative heat conduction operator dT_i/dt = Σ_j 2·κ·(m_j/ρ_j)·(T_i - T_j)·(r_ij · ∇W_ij)/(|r_ij|² + 0.01·h²) when enable_thermal_conduction is enabled.',
        defaultVal: 1.0e-5,
        solverScope: 'SPH'
    },
    'enable_gas_splitting': {
        key: 'enable_gas_splitting',
        label: 'Adaptive Gas Particle Splitting',
        category: 'SPH Discretization & Smoothing',
        shortDesc: 'Dynamically split highly expanded fluid/gas particles into daughter octets (with per-material overrides on Material nodes)',
        detailedDesc: 'When enabled on SPHDomain3D, reacted explosive gas or fluid particles whose smoothing length expands past h_i > split_ratio · h₀ are conservatively split into daughter particles within the pre-allocated split_capacity_factor SoA pool, preserving exact mass, momentum, and internal energy. On Material nodes, Default inherits solver behavior (gas/reacted HE only), Enabled opts in fluid/gas splitting, and Disabled suppresses splitting for that material (recommended for confined cased charges).',
        defaultVal: false,
        solverScope: 'SPH'
    },
    'split_ratio': {
        key: 'split_ratio',
        label: 'Gas Particle Split Threshold (h / h₀)',
        unit: 'dim',
        category: 'SPH Discretization & Smoothing',
        shortDesc: 'Smoothing length expansion ratio h / h₀ triggering adaptive daughter particle refinement',
        detailedDesc: 'Threshold ratio h_i / h₀ (default 2.5, corresponding to ~15.6× volume expansion) at which an expanding gas particle splits into daughter particles when enable_gas_splitting is enabled.',
        defaultVal: 2.5,
        solverScope: 'SPH'
    },
    'split_capacity_factor': {
        key: 'split_capacity_factor',
        label: 'Particle Pool Capacity Multiplier',
        unit: 'dim',
        category: 'SPH Discretization & Smoothing',
        shortDesc: 'Pre-allocated GPU SoA buffer multiplier (≥ 1.0) reserved at initialization for zero-allocation gas splitting',
        detailedDesc: 'Pre-allocates N_cap = ceil(N_init · split_capacity_factor) particle slots in GPU SoA memory during initialization (Directive 13: zero hot-path dynamic allocations). Set to 1.0 when gas splitting is disabled, or 1.5–4.0 when adaptive gas splitting is active.',
        defaultVal: 1.5,
        solverScope: 'SPH'
    },
    'max_split_level': {
        key: 'max_split_level',
        label: 'Max Recursive Split Generations',
        unit: 'gen',
        category: 'SPH Discretization & Smoothing',
        shortDesc: 'Maximum octant split generations (0–3) allowed per particle to prevent runaway 8^k cascading refinement',
        detailedDesc: 'Caps the number of recursive 1-to-8 octant splits a particle lineage can undergo (default 2 → up to 64× particle refinement). Prevents unbounded cascading splits and timestep collapse.',
        defaultVal: 2,
        solverScope: 'SPH'
    },
    'enable_hydrostatic_init': {
        key: 'enable_hydrostatic_init',
        label: 'Hydrostatic Equilibrium Initialization',
        category: 'Physics & Stratification',
        shortDesc: 'Initialize fluid/soil particle pressures and densities in exact gravity hydrostatic balance',
        detailedDesc: 'When enabled, integrates p(z) = ambient_pressure + ρ · |g_z| · max(0, hydrostatic_surface_z - z) and compresses initial fluid/Tait-water particle densities ρ(p) via the inverse EOS so submerged UNDEX and free-surface domains start in quiescent static equilibrium.',
        defaultVal: false,
        solverScope: 'SPH'
    },
    'ambient_pressure': {
        key: 'ambient_pressure',
        label: 'Reference Surface / Ambient Pressure (p₀)',
        unit: 'Pa',
        category: 'Physics & Stratification',
        shortDesc: 'Free-surface atmospheric or overburden reference pressure p₀ (Pa)',
        detailedDesc: 'Baseline pressure p₀ (Pa) applied at z = hydrostatic_surface_z during hydrostatic initialization and along Transmitting far-field boundaries (e.g. 0 Pa gauge or 101325 Pa absolute atmospheric pressure).',
        defaultVal: 0.0,
        solverScope: 'SPH'
    },
    'hydrostatic_surface_z': {
        key: 'hydrostatic_surface_z',
        label: 'Hydrostatic Free-Surface Elevation (z_surf)',
        unit: 'm',
        category: 'Physics & Stratification',
        shortDesc: 'Vertical Z coordinate of the undisturbed fluid free surface for hydrostatic head calculation',
        detailedDesc: 'Vertical coordinate z_surf (meters) where hydrostatic gauge head is zero (p = ambient_pressure). Particles below z_surf receive overburden head Δp = ρ · |g_z| · (z_surf - z).',
        defaultVal: 0.0,
        solverScope: 'SPH'
    },
    'gravity_x': {
        key: 'gravity_x',
        label: 'Gravity Acceleration X (g_x)',
        unit: 'm/s²',
        category: 'Physics & Stratification',
        shortDesc: 'Gravitational body-force acceleration component along global X-axis',
        detailedDesc: 'Constant gravitational acceleration component g_x (m/s²) added to all non-fixed SPH particles.',
        defaultVal: 0.0,
        solverScope: 'SPH'
    },
    'gravity_y': {
        key: 'gravity_y',
        label: 'Gravity Acceleration Y (g_y)',
        unit: 'm/s²',
        category: 'Physics & Stratification',
        shortDesc: 'Gravitational body-force acceleration component along global Y-axis',
        detailedDesc: 'Constant gravitational acceleration component g_y (m/s²) added to all non-fixed SPH particles.',
        defaultVal: 0.0,
        solverScope: 'SPH'
    },
    'morton_sort_interval': {
        key: 'morton_sort_interval',
        label: 'Morton Z-Order Re-Sort Interval',
        unit: 'steps',
        category: 'SPH Meshless Numerics',
        shortDesc: 'Steps between 64-bit Morton Z-order spatial memory compaction passes for GPU warp coalescing',
        detailedDesc: 'Controls how every N steps the particle SoA arrays are physically reordered along a 64-bit 3D Morton Z-order space-filling curve while the uniform/hierarchical neighbor hash is rebuilt every step. Values of 8–20 maximize L1/L2 GPU cache hit rates with negligible radix-sort overhead.',
        defaultVal: 10,
        solverScope: 'SPH'
    },
    'is_rigid': {
        key: 'is_rigid',
        label: 'Rigid 6-DOF Body Kinematics',
        category: 'SPH Body Constraints',
        shortDesc: 'Integrate this SPH body as an undeformable 6-DOF rigid body accumulating net hydrodynamic forces & torques',
        detailedDesc: 'When enabled, bypasses internal stress deformation on this body and integrates net contact/Riemann forces and torques about its center of mass as a rigid 6-DOF assembly (useful for rigid projectiles, anvils, or test fixtures).',
        defaultVal: false,
        solverScope: 'SPH'
    },
    'is_fixed': {
        key: 'is_fixed',
        label: 'Fixed / Encastre Boundary Particles',
        category: 'SPH Body Constraints',
        shortDesc: 'Pin all particles in this object at zero velocity (v = 0) as a stationary ghost/wall boundary',
        detailedDesc: 'Locks particle positions and velocities (v = 0, a = 0) throughout the simulation while still participating in Adami-Hu-Adams wall pressure extrapolation and Riemann boundary reflection.',
        defaultVal: false,
        solverScope: 'SPH'
    }
};

// ============================================================================
// 2. MASTER NODE-TYPE DOCUMENTATION REGISTRY (ALL 38 NODES)
// ============================================================================

export const NODE_DEFINITIONS: Record<string, NodeDefinition> = {
    'DomainMesh': {
        type: 'DomainMesh',
        title: '1D Spherical Radial Domain Mesh',
        category: '1D CFD Gas Dynamics',
        shortDesc: 'Structured 1D spherical radial finite-volume grid defining outer radius, cell size dr, and boundary conditions.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>1D Spherical Radial Domain Mesh</strong> discretizes a spherical radial line <code>r ∈ [0, domain_radius]</code> into <code>N = round(domain_radius / cell_size)</code> uniform finite-volume shells. It establishes sub-millimeter resolution for early-time Chapman-Jouguet detonation wave propagation and spherical blast expansion prior to optional 2D or 3D multi-stage remapping.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Governing Physics & Formulations</div>
                <p>Governed by the 1D spherically symmetric compressible Euler equations with exact geometric volume and area metrics:</p>
                <div class="node-doc-code">∂U/∂t + (1 / r²) · ∂(r² · F(U))/∂r = [0, 2p / r, 0, ...]ᵀ</div>
                <p>Exact spherical reflection (<code>u_r = 0</code>) is enforced at the origin <code>r = 0</code>, while <code>right_bc</code> at <code>r = domain_radius</code> supports non-reflecting outflow (<code>Transmitting</code>), rigid containment (<code>Reflecting</code>), or automatic shock-arrival cutoff (<code>Terminate</code>).</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Inputs & Upstream Connections</div>
                <p>Standalone spatial discretization root node; requires no upstream inputs.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Outputs & Telemetry</div>
                <ul>
                    <li><strong>Grid (mesh):</strong> Connects directly to <code>CFDSolver</code> (and optionally <code>Charge1D</code> / <code>VirtualGauges</code>) to supply radial cell centers <code>r_i = (i + 0.5) · dr</code> and boundary flags.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Key Parameter Tuning Guide</div>
                <ul>
                    <li><code>domain_radius</code>: Set slightly smaller than the shortest distance from the burst center to the nearest ground plane or 2D/3D obstacle when used as a Stage 1 remap source.</li>
                    <li><code>cell_size</code>: Recommended <code>0.00025–0.001 m</code> (<code>0.25–1.0 mm</code>) to resolve the Von Neumann / Chapman-Jouguet detonation spike with minimal numerical diffusion.</li>
                    <li><code>right_bc</code>: Set to <code>Transmitting</code> for open-air waveform recording, <code>Reflecting</code> for spherical blast chambers, or <code>Terminate</code> to stop automatically right before shock exit.</li>
                </ul>
            </div>
        `
    },

    'Material': {
        type: 'Material',
        title: 'Universal Material & Constitutive Model',
        category: 'Material & Thermodynamic Equations of State',
        shortDesc: 'Universal constitutive and EOS specification node covering all 24 solid, geomaterial, ceramic, foam, fluid, and energetic formulations across CFD, MPM (2D/3D), and FEM.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>Material</strong> node is the single source of truth for constitutive behavior and Equations of State (EOS) across FV CFD, 2D/3D MPM, and 3D FEM. Selecting a constitutive model filters the validated preset library and exposes only the physically active parameters.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Supported Constitutive & EOS Models</div>
                <ul>
                    <li><strong>Elastic &amp; Metal Plasticity:</strong> <code>Linear Elastic</code> (*MAT_001), <code>Hypoelastic</code> (J2 + optional Cowper-Symonds rate sensitivity *MAT_024), <code>Johnson-Cook + Mie-Grüneisen</code> (*MAT_015), <code>Steinberg-Guinan</code> (*MAT_011), and corotational <code>Hill48 Orthotropic</code>.</li>
                    <li><strong>Polymers, Foams &amp; Ceramics:</strong> <code>Hyperelastic (Yeoh)</code>, <code>Hyperelastic (Mooney-Rivlin)</code> (*MAT_027), <code>Crushable Foam</code> (Deshpande-Fleck / *MAT_063), and <code>Johnson-Holmquist JH-2</code> (*MAT_110) brittle armor ceramics with pressure-bulking damage.</li>
                    <li><strong>Concrete Formulations:</strong> <code>RHT Concrete</code> (with elastic limit ratio <code>rht_f_el_c</code>), <code>Karagozian &amp; Case (K&amp;C)</code> (*MAT_072R3), <code>CSCM Concrete</code> (*MAT_159), and <code>Concrete Damage Plasticity (CDP)</code> with Bažant crack-band regularization.</li>
                    <li><strong>Geomaterials &amp; Rock Mass:</strong> <code>Drucker-Prager</code>, 3D principal-stress <code>Mohr-Coulomb</code> (*MAT_173), <code>Geological Cap (MAT_025)</code> with DiMaggio-Sandler elliptical compaction, and <code>Hoek-Brown Rock</code> jointed mass plasticity.</li>
                    <li><strong>Fluids &amp; Energetics:</strong> Configurable <code>Ideal Gas</code> (arbitrary γ, R), <code>Tait Water</code>, <code>JWL Detonation Gas</code>, <code>Ideal Gas Charge</code>, <code>JWL Programmed Burn</code>, <code>Lee-Tarver Ignition &amp; Growth</code>, and <code>CREST Reactive Burn</code>.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Inputs & Upstream Connections</div>
                <ul>
                    <li>Connects to <strong>ThePainter</strong>, <strong>Charge1D/2D/3D</strong>, <strong>MPMObject2D/3D</strong>, <strong>FEMObject3D</strong>, <strong>MarineHarbourDomain</strong>, and Solvers.</li>
                </ul>
            </div>
        `
    },

    'Charge1D': {
        type: 'Charge1D',
        title: '1D Spherical Explosive Charge',
        category: '1D CFD Gas Dynamics',
        shortDesc: '1D spherical high-explosive charge coupling mass, radius, and energetic JWL/Ideal-Gas EOS.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>Charge1D</strong> node defines a concentric spherical high-explosive charge centered at <code>r = 0</code> in a 1D radial domain. It bi-directionally synchronizes explosive mass <code>M</code> and outer charge radius <code>R_c</code> with the connected energetic <strong>Material</strong> reference density <code>ρ₀</code>.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Governing Physics & Formulations</div>
                <p>Enforces exact spherical mass-volume consistency across radial shells <code>r ≤ R_c</code>:</p>
                <div class="node-doc-code">M = (4/3) · π · R_c³ · ρ₀   ⇔   R_c = (3M / (4π · ρ₀))^(1/3)</div>
                <p>Cells inside <code>R_c</code> are initialized with unreacted explosive / detonation product state and chemical detonation energy <code>e₀</code>.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Inputs & Upstream Connections</div>
                <ul>
                    <li><strong>Material (material):</strong> Connects to a <code>Material</code> node configured with <code>JWL Detonation Gas</code> or <code>Ideal Gas Charge</code>.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Outputs & Telemetry</div>
                <ul>
                    <li><strong>Charge Spec (charge):</strong> Connects to <code>CFDSolver</code> to seed initial high-explosive mass, radius, and JWL thermodynamic parameters, and renders the red core zone on the <code>1D_CHART</code> schematic.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Key Parameter Tuning Guide</div>
                <ul>
                    <li><code>charge_mass</code>: Total spherical explosive mass in kg (editing automatically updates <code>charge_radius</code> from <code>ρ₀</code>).</li>
                    <li><code>charge_radius</code>: Outer spherical radius in meters (must satisfy <code>0 &lt; charge_radius &lt; domain_radius</code> and span at least 10–20 radial cells for accurate detonation build-up).</li>
                </ul>
            </div>
        `
    },

    'Charge2D': {
        type: 'Charge2D',
        title: '2D Axisymmetric Charge',
        category: '2D Axisymmetric CFD',
        shortDesc: '2D Spherical or cylindrical charge geometry with spatial centroid positioning.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>Charge2D</strong> node defines the spatial positioning and geometry of high-explosive charges in 2D axisymmetric (r-z) or planar domains. Supports spherical and cylindrical geometries with arbitrary aspect ratios.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Key Parameters</div>
                <ul>
                    <li><code>charge_shape</code>: Sphere or Cylinder.</li>
                    <li><code>charge_r</code>, <code>charge_z</code>: Radial and axial centroid coordinates (m).</li>
                    <li><code>charge_aspect_ratio</code>: Length-to-diameter ratio (L/D) for cylindrical charges.</li>
                </ul>
            </div>
        `
    },

    'Charge3D': {
        type: 'Charge3D',
        title: '3D High-Explosive Charge',
        category: '3D Multi-Material CFD',
        shortDesc: '3D Cartesian spherical, cylindrical, or rectangular block charge with 3-axis Euler orientation.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>Charge3D</strong> node defines complex 3D high-explosive charge geometries in full Cartesian space. Supports Spheres, Cylinders with arbitrary orientation, and rectangular Blocks (slabs).</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Key Parameters</div>
                <ul>
                    <li><code>charge_shape</code>: Sphere, Cylinder, or Block.</li>
                    <li><code>ppc</code>: Lagrangian particle sampling density per cell for detonation product gases (default 64). Controls tracer resolution to prevent gas bubble dissipation during massive volumetric expansion.</li>
                    <li><code>charge_x</code>, <code>charge_y</code>, <code>charge_z</code>: Cartesian coordinates of charge center.</li>
                    <li><code>charge_rot_x</code>, <code>charge_rot_y</code>, <code>charge_rot_z</code>: 3-axis Euler rotation angles (degrees) to orient directional blast charges.</li>
                </ul>
            </div>
        `
    },

    'ThePainter': {
        type: 'ThePainter',
        title: 'Initial Conditions Painter',
        category: '1D CFD Gas Dynamics',
        shortDesc: 'Maps spatial cells to physical material thermodynamic states for simulation initialization.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>ThePainter</strong> node serves as the initial condition compositor for 1D CFD simulations. It takes a DomainMesh, Air Material, and Charge Material, and paints the initial density, pressure, velocity, and species mass fractions across all grid cells.</p>
            </div>
        `
    },

    'CFDSolver': {
        type: 'CFDSolver',
        title: '1D Spherical Compressible CFD Solver',
        category: '1D CFD Gas Dynamics',
        shortDesc: 'High-order 1D spherical multi-material Euler solver with JWL programmed burn and lossless 9-channel remap export.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>CFDSolver</strong> node integrates the 1D spherically symmetric multi-material compressible Euler equations on CPU SIMD threads. It resolves central Chapman-Jouguet detonation, JWL product gas expansion, secondary shocks, and free-air blast propagation in milliseconds, serving both as a standalone 1D analyzer and as Stage 1 for <code>1D → 2D</code> and <code>1D → 3D</code> remap pipelines.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Governing Physics & Formulations</div>
                <p>Integrates the conservative multi-phase Kapila/Allaire-style Euler system in spherical coordinates:</p>
                <div class="node-doc-code">∂/∂t [ρ, ρu_r, ρE, α₁ρ₁, α₂ρ₂, α₁, α₂]ᵀ + (1/r²)·∂/∂r (r²·F) = S_sph + S_burn</div>
                <p>Defaults to 2nd-order spatial reconstruction with Minmod/MUSCL slope limiting, SSP-RK2 / RK3 / RK4 temporal integration, and AUSM+ or Rusanov shock-capturing fluxes.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Inputs & Upstream Connections</div>
                <ul>
                    <li><strong>DomainMesh (mesh):</strong> Supplies radial domain extent <code>domain_radius</code>, cell spacing <code>dr</code>, and outer boundary condition.</li>
                    <li><strong>Air Material (air):</strong> Supplies ambient Ideal Gas thermodynamic baseline (<code>ρ_air, p_atm, γ</code>).</li>
                    <li><strong>Charge1D (charge):</strong> Supplies spherical high-explosive mass, radius, and JWL / Ideal Gas EOS parameters.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Outputs & Telemetry</div>
                <ul>
                    <li><strong>9-Channel Binary Radial Frames (<code>BIN_FRAME</code>):</strong> Streams <code>[p, ρ, u_r, e, α₁, α₂, α_air, α₁ρ₁, α₂ρ₂]</code> for interactive <code>1D_CHART</code> interrogation, history scrubbing, and exact mass/energy-conserving 2D/3D remapping.</li>
                    <li><strong>Virtual Gauges:</strong> Linearly interpolates radial overpressure and impulse waveforms at probe standoffs (including mirrored Stage 2 remap probes).</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Key Parameter Tuning Guide</div>
                <ul>
                    <li><code>endtime</code>: Physical stop time (s). In a Remap pipeline, set <code>endtime</code> so the shock front <code>R_shock</code> stays comfortably inside <code>domain_radius</code> and before the nearest 2D/3D obstacle standoff.</li>
                    <li><code>cfl</code>: Courant stability factor (<code>0.40</code> recommended for strong CJ detonation transients).</li>
                    <li><code>precision</code>: Defaults to <code>double</code> (FP64) for machine-precision spherical mass and energy conservation at minimal 1D RAM cost.</li>
                </ul>
            </div>
        `
    },

    'TelemetryText': {
        type: 'TelemetryText',
        title: 'Live Terminal Text Telemetry',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Live monospaced columnar text stream with phase timing breakdowns, memory diagnostics, and font controls.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>TelemetryText</strong> node provides a real-time console log and metric stream from the running solver binary over WebSockets. It organizes simulation telemetry into clean, fixed-width monospaced columns or compact logs, avoiding untidy mid-word line wraps in narrow panels.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Governing Physics & Formulations</div>
                <p>Monitors physical integration steps, current simulation time (<em>t_sim</em>), adaptive acoustic/hydrodynamic CFL time steps (<em>Δt</em>), and phase timing breakdowns:</p>
                <div class="node-doc-code">t_step = t_compute (PHYS) + t_io (IO) + t_comms (COM)</div>
                <p>Simultaneously monitors host RAM (Resident Set Size) and GPU device VRAM allocation to ensure execution within physical memory limits.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Inputs & Upstream Connections</div>
                <ul>
                    <li>Receives telemetry envelopes from <strong>CFDSolver</strong>, <strong>CFDSolver2D</strong>, <strong>CFDSolver3D</strong>, <strong>MPMDomain2D</strong>, <strong>MPMDomain3D</strong>, <strong>FEMDomain3D</strong>, or coupling managers.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Outputs & Telemetry</div>
                <p>Renders live columnar tables with sticky header navigation, customizable zoom levels, and filtered message streams.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Key Parameter Tuning Guide</div>
                <ul>
                    <li><code>stream_layout</code>: Set to <em>Live Page (In-Place)</em> for a full status dashboard, <em>Multi-Line Cards</em> for boxed blocks, <em>Dual-Deck (Page + Log)</em> for pinned status + events, <em>Columnar (Fixed-Width)</em> for fixed tables, or <em>Ultra-Compact</em> for narrow docks.</li>
                    <li><code>show_timing_breakdown</code>: Enable to isolate solver bottlenecks across computation (PHYS), disk write (IO), and telemetry packaging (COM).</li>
                    <li><code>show_memory</code>: Enable to detect particle multiplication or mesh expansion memory growth in RAM and VRAM.</li>
                    <li><code>font_size</code>: Adjust text size between 8px and 22px, or hold <code>Ctrl</code> and scroll the mouse wheel over the viewport.</li>
                </ul>
            </div>
        `
    },

    'TelemetryGraph': {
        type: 'TelemetryGraph',
        title: '1D Line Chart Telemetry',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Real-time 1D spatial profile viewer plotting pressure, density, velocity, and energy profiles.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>TelemetryGraph</strong> node renders live 60 FPS HTML5 Canvas line plots of 1D spatial solution profiles. Visualizes shock wave steepening, overpressure peaks, and rarefaction waves across the spatial domain.</p>
            </div>
        `
    },

    'DomainMesh2D': {
        type: 'DomainMesh2D',
        title: '2D Axisymmetric / Planar Mesh',
        category: '2D Axisymmetric CFD',
        shortDesc: '2D Cylindrical r-z or Cartesian x-y grid domain with structured uniform cell discretization.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>DomainMesh2D</strong> node discretizes a 2D cylindrical axisymmetric (r-z) or Cartesian (x-y) domain into structured uniform finite-volume cells. Defines boundary conditions for r_min (centerline symmetry axis), r_max, z_min, and z_max.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Governing Physics</div>
                <p>For Axisymmetric mode, incorporates cylindrical volume metrics (<em>2πr dr dz</em>) and radial momentum geometric source terms (<em>p/r</em>) to accurately capture 3D spherical blast propagation on a fast 2D computational slice.</p>
            </div>
        `
    },

    'SparseDomainMesh2D': {
        type: 'SparseDomainMesh2D',
        title: '2D Sparse Tile Block Mesh',
        category: '2D Axisymmetric CFD & MPM',
        shortDesc: '2D Sparse 8×8 tile-block background grid sharing 100% of DomainMesh2D capabilities while allocating memory only for active particle tiles.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>SparseDomainMesh2D</strong> node provides a sparse 8×8 tile-block background grid for 2D Material Point Method (MPM) and coupled FSI models. It shares 100% of the parameters, boundary conditions, and topological connections of <code>DomainMesh2D</code>, and can be toggled in-place with a single click between Dense and Sparse storage modes.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Governing Physics & Formulations</div>
                <p>Partitions the logical <code>(nx + 1) × (ny + 1)</code> nodal grid into <code>8 × 8</code> tile blocks (<code>64 nodes/tile</code>). A lightweight dense tile directory maps logical tile coordinates <code>(bx, by) = (i >> 3, j >> 3)</code> in O(1) time to a compact pool of active tiles touched by MPM particles (plus a 2-node B-spline stencil halo). Unoccupied vacuum regions consume zero nodal state memory while preserving exact mathematical equivalence with dense B-spline P2G/G2P transfers.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Inputs & Upstream Connections</div>
                <p>Standalone spatial domain definition node; requires no upstream connections.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Outputs & Telemetry</div>
                <ul>
                    <li><strong>Grid (mesh):</strong> Connects to <code>MPMDomain2D</code> or <code>CFDSolver2D</code> to supply domain bounds, cell size, boundary conditions, and sparse tile activation.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Key Parameter Tuning Guide</div>
                <ul>
                    <li><strong>cell_size:</strong> Controls background grid spacing <code>dx</code>; smaller values increase spatial resolution while sparse tiling keeps RAM proportional only to occupied particle volume.</li>
                    <li><strong>Boundary Conditions (bc_x_min..bc_y_max):</strong> Enforces Slip, No-Slip, Outflow, or Symmetry conditions identically on active boundary tiles.</li>
                </ul>
            </div>
        `
    },

    'DetonatorLocation': {
        type: 'DetonatorLocation',
        title: '2D Detonation Point Location',
        category: '2D Axisymmetric CFD',
        shortDesc: 'Specifies the spatial point source coordinates and hotspot radius for 2D detonation initiation.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>DetonatorLocation</strong> node establishes the initiation point in 2D space (r, z) where Chapman-Jouguet detonation begins. Sets the initial hot-spot radius to trigger self-sustaining detonation wave expansion.</p>
            </div>
        `
    },

    'DetonatorLocation3D': {
        type: 'DetonatorLocation3D',
        title: '3D Detonation Point Location',
        category: 'Point Detonator & Ignition',
        shortDesc: 'Specifies 3D Cartesian coordinates (x,y,z) and hotspot radius for explosive initiation in CFD and MPM solvers.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>DetonatorLocation3D</strong> node defines the exact 3D Cartesian point (x, y, z) and initiation radius for point-source explosive initiation across both Eulerian CFD and Lagrangian MPM simulation pipelines:</p>
                <ul>
                    <li><strong>3D CFD Solvers (Eulerian):</strong> Seeds initial high-temperature, high-pressure CJ detonation gas kernels in multi-material JWL or ideal gas blast hydrodynamics.</li>
                    <li><strong>3D MPM Solvers (Lagrangian):</strong> Provides hot-spot point ignition for energetic solid materials configured with the <strong>CREST Reactive Burn + Davis EOS</strong> constitutive model. Particles falling within the detonator initiation radius receive shock entropy seeding (s_shock &ge; 1.5 &times; s_threshold), full reaction progress (&lambda; = 1.0), and specific internal energy (e_int = q_det), initiating self-propagating detonation waves across the particle cloud.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Inputs & Upstream Connections</div>
                <p>This node is a standalone spatial source node and does not require upstream inputs.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Outputs & Downstream Connections</div>
                <ul>
                    <li><strong>Detonator Spec (detonator):</strong> Connects to the <code>detonator</code> input port of <code>CFDSolver3D</code> (for Eulerian blast simulations) or <code>MPMDomain3D</code> (for pure MPM CREST reactive burn simulations).</li>
                </ul>
            </div>
        `
    },


    'RemapNode': {
        type: 'RemapNode',
        title: 'Solution Remapper (1D → 2D)',
        category: 'Remap & State Interpolation',
        shortDesc: 'Maps converged 1D spherical blast profiles onto a 2D axisymmetric (r-z) computational mesh.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>RemapNode</strong> (1D → 2D) transfers a high-resolution 1D spherical blast wave profile onto a 2D axisymmetric <code>(r, z)</code> domain around burst origin <code>(explosive_r, explosive_z)</code>. Early detonation physics execute at sub-millimeter 1D resolution before 2D ground Mach reflection or structural FSI begins.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Governing Physics & Formulations</div>
                <p>Evaluates radial distance <code>R = √((r - r₀)² + (z - z₀)²)</code> for each 2D cell inside <code>R_remap</code>, linearly interpolating conserved density, radial velocity vector projection <code>(u_r, u_z) = u_1D(R) · [(r - r₀)/R, (z - z₀)/R]</code>, multi-material phase densities <code>(α₁ρ₁, α₂ρ₂)</code>, and exact JWL / Ideal Gas mixture total energy.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Inputs & Upstream Connections</div>
                <ul>
                    <li><strong>Upstream 1D Model (<code>source_model_id</code>):</strong> References a workspace 1D spherical <code>CFDSolver</code> model whose <code>endtime</code> defines the physical remap handoff time <code>t_remap</code>.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Outputs & Telemetry</div>
                <ul>
                    <li><strong>Remap Port (<code>remap</code>):</strong> Connects to <code>CFDSolver2D</code> (automatically setting <code>init_mode = From1D</code>) and seamlessly stitches early-time <code>[0, t_remap)</code> virtual gauge histories onto Stage 2 probes.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Key Parameter Tuning Guide</div>
                <ul>
                    <li><code>explosive_r</code>, <code>explosive_z</code>: Keep <code>explosive_r = 0.0 m</code> on the symmetry axis for true axisymmetric height-of-burst (<code>explosive_z = HOB</code>).</li>
                    <li><code>remap_radius</code>: Set to <code>0.0 m</code> to remap the entire 1D domain, or specify a positive cutoff <code>R_remap</code> smaller than the nearest 2D wall/ground standoff.</li>
                </ul>
            </div>
        `
    },

    'Remap1DTo2DNode': {
        type: 'Remap1DTo2DNode',
        title: 'Remapper (1D → 2D)',
        category: 'Remap & State Interpolation',
        shortDesc: 'Maps converged 1D spherical blast solution onto 2D axisymmetric (r-z) mesh at specified burst origin.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>Remap1DTo2DNode</strong> links an upstream Stage 1 1D spherical blast model to a Stage 2 2D axisymmetric <code>CFDSolver2D</code> (or <code>FSICoupler2D</code>) domain. Running Stage 2 automatically executes Stage 1 if unrun, maps the 9-channel radial blast state at <code>t = endtime_1D</code>, and continues 2D time integration seamlessly.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Governing Physics & Formulations</div>
                <p>Projects spherical 1D states onto 2D cylindrical coordinates via radial distance <code>R = √((r - r₀)² + (z - z₀)²)</code> with strict thermodynamic JWL/Ideal-Gas mixture energy reconstruction and exact ambient preservation outside <code>R_remap</code>.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Inputs & Upstream Connections</div>
                <ul>
                    <li><strong>Upstream 1D Model (<code>source_model_id</code>):</strong> Workspace 1D spherical CFD model providing the radial shock state and material EOS definitions.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Outputs & Telemetry</div>
                <ul>
                    <li><strong>Target 2D Solver (<code>target_solver</code>):</strong> Connects to <code>CFDSolver2D</code>, rendering burst-origin and <code>R_remap</code> clearance overlays in <code>2D_CONTOUR</code> and unifying Stage 1 + Stage 2 gauge histories.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Key Parameter Tuning Guide</div>
                <ul>
                    <li><code>explosive_r</code>, <code>explosive_z</code>: Burst coordinates in meters (typically <code>explosive_r = 0.0</code>, <code>explosive_z = height_of_burst</code>).</li>
                    <li><code>remap_radius</code>: Radial cutoff in meters (<code>0.0</code> = full 1D domain radius). Ensure shock front <code>R_shock &lt; remap_radius</code> before ground or obstacle contact.</li>
                </ul>
            </div>
        `
    },

    'Remap1DTo3DNode': {
        type: 'Remap1DTo3DNode',
        title: 'Remapper (1D → 3D)',
        category: 'Remap & State Interpolation',
        shortDesc: '27-point subgrid quadrature spherical mapping of 1D blast solution onto 3D Cartesian CFD/FSI domains.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>Remap1DTo3DNode</strong> maps a high-resolution 1D spherical detonation and airblast profile onto a 3D Cartesian mesh around burst center <code>(explosive_x, explosive_y, explosive_z)</code>. Eliminates 3D ignition grid-orientation artifacts and accelerates early detonation computation by 3–4 orders of magnitude.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Governing Physics & Formulations</div>
                <p>Performs conservative <code>3 × 3 × 3</code> (27-point) Gauss-Legendre / sub-cell volumetric quadrature over every 3D finite-volume cell intersecting the spherical blast wave:</p>
                <div class="node-doc-code">U_ijk = (1 / ΔV) · ∑_q w_q · U_1D( ‖x_q - x_0‖ )</div>
                <p>Preserves total mass, radial momentum projection, total energy, and multi-material JWL phase densities while respecting solid IBM obstacle masks and strict radial cutoff <code>R_remap</code>.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Inputs & Upstream Connections</div>
                <ul>
                    <li><strong>Upstream 1D Model (<code>source_model_id</code>):</strong> Workspace 1D spherical CFD model supplying the radial blast profile and explosive/air EOS parameters.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Outputs & Telemetry</div>
                <ul>
                    <li><strong>Target 3D Solver (<code>target_solver</code>):</strong> Connects to <code>CFDSolver3D</code> (standalone or coupled with <code>FSICoupler3D</code> / <code>FEMFSICoupler3D</code>), rendering 3D charge core + wireframe <code>R_remap</code> spheres and stitching <code>[0, t_remap)</code> gauge histories.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Key Parameter Tuning Guide</div>
                <ul>
                    <li><code>explosive_x</code>, <code>explosive_y</code>, <code>explosive_z</code>: 3D Cartesian coordinates (m) of the spherical burst center inside <code>DomainMesh3D</code>.</li>
                    <li><code>remap_radius</code>: Spherical mapping cutoff (<code>0.0 m</code> = full 1D domain). Keep the remapped shock front clear of 3D walls, ground planes, and structural FSI surfaces at handoff time.</li>
                </ul>
            </div>
        `
    },

    'Remap2DTo3DNode': {
        type: 'Remap2DTo3DNode',
        title: 'Remapper (2D → 3D)',
        category: 'Remap & State Interpolation',
        shortDesc: 'Cylindrical revolution mapping of 2D axisymmetric blast fields into 3D Cartesian CFD/FSI domains.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>Remap2DTo3DNode</strong> revolves a converged 2D axisymmetric <code>(r, z)</code> blast field (including ground reflection and Mach stem formation) around vertical axis <code>(x = explosive_x, y = explosive_y)</code> with axial datum offset <code>explosive_z</code> into a full 3D Cartesian domain.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Governing Physics & Formulations</div>
                <p>Maps 3D sub-cell quadrature points <code>(x, y, z)</code> to axisymmetric coordinates <code>r_cyl = √((x - x₀)² + (y - y₀)²)</code> and <code>z_2D = z - z₀</code> via bilinear <code>(r, z)</code> interpolation, rotating 2D radial momentum <code>ρu_r</code> into horizontal Cartesian components <code>(ρu_x, ρu_y)</code> and preserving vertical momentum <code>ρu_z</code>.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Inputs & Upstream Connections</div>
                <ul>
                    <li><strong>Upstream 2D Model (<code>source_model_id</code>):</strong> Workspace 2D axisymmetric CFD model (standalone or Stage 2 of a <code>1D → 2D → 3D</code> cascade).</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Outputs & Telemetry</div>
                <ul>
                    <li><strong>Target 3D Solver (<code>target_solver</code>):</strong> Connects to <code>CFDSolver3D</code> (automatically setting <code>init_mode = From2D</code>) and carries upstream gauge histories into Stage 3.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Key Parameter Tuning Guide</div>
                <ul>
                    <li><code>explosive_x</code>, <code>explosive_y</code>: Horizontal 3D coordinates (m) of the 2D symmetry axis <code>r = 0</code>.</li>
                    <li><code>explosive_z</code>: Vertical 3D Z coordinate corresponding to <code>z_2D = 0</code> (typically <code>0.0 m</code> when matching ground planes).</li>
                    <li><code>remap_radius</code>: Cylindrical radial cutoff (<code>0.0 m</code> = full 2D radial extent <code>max_r</code>).</li>
                </ul>
            </div>
        `
    },

    'Remap3DTo3DNode': {
        type: 'Remap3DTo3DNode',
        title: 'Remapper (3D → 3D)',
        category: 'Remap & State Interpolation',
        shortDesc: 'Conservative 3D-to-3D state transfer onto a new 3D mesh resolution, domain extent, or FSI configuration.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>Remap3DTo3DNode</strong> maps a converged 3D Cartesian blast field (pressure, density, momentum, total energy, and species volume fractions) from an upstream 3D stage onto a new 3D target mesh with different resolution, domain bounds, or structural/FSI obstacles.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Governing Physics & Formulations</div>
                <p>Uses 27-point (3×3×3) conservative sub-cell Gauss quadrature with trilinear interpolation from the upstream <code>CFDBulkSnapshot3D</code> buffer, translating coordinates by <code>Δ = (x_expl - x_src, y_expl - y_src, z_expl - z_src)</code>. Charge EOS and afterburn parameters are automatically inherited from the upstream pipeline, and ambient air is inherited unless locally overridden.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Inputs & Upstream Connections</div>
                <ul>
                    <li><strong>Upstream 3D Model (<code>source_model_id</code>):</strong> Workspace 3D CFD/FSI model whose bulk snapshot is exported via <code>EXPORT_REMAP_3D</code>.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Outputs & Telemetry</div>
                <ul>
                    <li><strong>Target 3D Solver (<code>target_solver</code>):</strong> Connects to <code>CFDSolver3D</code> (automatically setting <code>init_mode = From3D</code>) and carries upstream gauge histories into the target stage.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Key Parameter Tuning Guide</div>
                <ul>
                    <li><code>explosive_x</code>, <code>explosive_y</code>, <code>explosive_z</code>: Target 3D coordinates (m) aligned with the upstream burst origin.</li>
                    <li><code>remap_radius</code>: Spherical radial cutoff around the target burst center (<code>0.0 m</code> = full upstream 3D bounding box).</li>
                </ul>
            </div>
        `
    },

    'HardwareConfig': {
        type: 'HardwareConfig',
        title: 'Hardware & Compute Execution Config',
        category: 'Hardware & Architecture',
        shortDesc: 'Selects execution hardware (CPU OpenMP / CUDA GPU) and numeric floating-point precision.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>HardwareConfig</strong> node configures the compute backend (CPU OpenMP vs CUDA GPU) and numeric precision (FP32 Single vs FP64 Double). Synchronizes across all solvers in the model.</p>
            </div>
        `
    },

    'CFDSolver2D': {
        type: 'CFDSolver2D',
        title: '2D Axisymmetric CFD Solver',
        category: '2D Axisymmetric CFD',
        shortDesc: 'High-order 2D axisymmetric / planar compressible Euler CFD solver.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>CFDSolver2D</strong> node solves the 2D multi-material compressible Euler equations on cylindrical r-z or planar x-y meshes. Features 2nd-order MUSCL/TVD and ADER schemes with AUSM+ flux splitting, multi-material JWL detonation, ground reflections, and Mach stem shock interactions.</p>
            </div>
        `
    },

    'TelemetryContour': {
        type: 'TelemetryContour',
        title: '2D Real-Time Heatmap Telemetry',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Real-time 2D color contour heatmap renderer for pressure, density, and velocity fields.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>TelemetryContour</strong> node renders live 60 FPS color contour heatmaps of dynamic physical fields (pressure, density, velocity magnitude, species fractions) streamed live from the 2D solver.</p>
            </div>
        `
    },

    'VTKOutput': {
        type: 'VTKOutput',
        title: 'VTK XML Snapshot Exporter',
        category: 'VTK & Disk I/O',
        shortDesc: 'Exports simulation state snapshots in standard VTK XML format (.vtu / .pvd) for ParaView.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>VTKOutput</strong> node manages high-performance disk streaming of simulation datasets in standard VTK XML Unstructured Grid (.vtu) and ParaView Collection (.pvd) formats. Supports CFD fluid grids, FEM solid meshes, and MPM particle swarms with ROI spatial cropping and stride decimation.</p>
            </div>
        `
    },

    'VirtualGauges': {
        type: 'VirtualGauges',
        title: 'Virtual Sensor Gauge Array',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Records pressure, overpressure, and impulse time-history at discrete spatial probe coordinates or massive external datasets.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>VirtualGauges</strong> node places numerical sensor probes at discrete spatial coordinates (x, y, z) or streams millions of unstructured probes from external files (CSV, binary coordinates, HDF5, or structural mesh nodes). Records continuous time-history series of blast overpressure, peak positive phase duration, specific impulse, density, and velocity. Supports direct asynchronous HDF5 chunked streaming, virtualized windowed UI exploration, and WebGPU point cloud visualization.</p>
            </div>
        `
    },

    'DomainMesh3D': {
        type: 'DomainMesh3D',
        title: '3D Cartesian Domain Mesh',
        category: '3D Multi-Material CFD',
        shortDesc: '3D Uniform structured Cartesian mesh defining 6-face boundary conditions and cell resolution.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>DomainMesh3D</strong> node defines a 3D uniform structured Cartesian grid with bounds (xmin..xmax, ymin..ymax, zmin..zmax) and uniform cell size (<code>cell_size</code>). Sets independent boundary conditions on all six domain faces (X-min, X-max, Y-min, Y-max, Z-min, Z-max).</p>
            </div>
        `
    },

    'SparseDomainMesh3D': {
        type: 'SparseDomainMesh3D',
        title: '3D Sparse Tile Block Mesh',
        category: '3D Multi-Material CFD & MPM',
        shortDesc: '3D Sparse 8×8×8 tile-block background grid sharing 100% of DomainMesh3D capabilities while reducing MPM grid RAM/VRAM by 85%–95%.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>SparseDomainMesh3D</strong> node defines a 3D sparse <code>8 × 8 × 8</code> tile-block Cartesian background grid for 3D MPM (CPU OpenMP and CUDA GPU), coupled Fluid-Structure Interaction (<code>FSICoupler3D</code>, <code>MarineHarbourDomain</code>), and MPM-FEM tied contact. It shares 100% of the parameters, 6-face boundary conditions, Lysmer-Kuhlemeyer absorbing dashpots, and orthogonal slice planes of <code>DomainMesh3D</code>, and can be toggled in-place with a single click between Dense and Sparse modes.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Governing Physics & Formulations</div>
                <p>Decomposes the logical <code>(nx + 1) × (ny + 1) × (nz + 1)</code> nodal lattice into <code>8 × 8 × 8</code> tile blocks (<code>512 nodes/tile</code>). A lock-free dense tile directory maps logical block coordinates <code>(bx, by, bz) = (i >> 3, j >> 3, k >> 3)</code> in O(1) time via bit-shifts to a compact active tile pool. Before each P2G transfer, tiles touched by particles (including the 2-node quadratic B-spline halo) are activated and zeroed on only the active tile pool, achieving 85%–95% RAM/VRAM reduction and eliminating whole-domain grid-reset bottlenecks while preserving exact bit-level stencil parity with dense grids.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Inputs & Upstream Connections</div>
                <p>Standalone 3D spatial domain node; requires no upstream connections.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Outputs & Telemetry</div>
                <ul>
                    <li><strong>Grid (mesh):</strong> Connects to <code>MPMDomain3D</code>, <code>CFDSolver3D</code>, <code>FEMDomain3D</code>, or <code>MarineHarbourDomain</code> to supply domain bounds, cell resolution, boundary conditions, and sparse MPM tile allocation.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Key Parameter Tuning Guide</div>
                <ul>
                    <li><strong>cell_size &amp; xmin..zmax:</strong> Define the logical bounding box and uniform grid spacing <code>dx</code>. Sparse tile blocks automatically track moving particles and expanding debris clouds inside these bounds.</li>
                    <li><strong>Boundary Conditions (bc_x_min..bc_z_max):</strong> Supports Slip, No-Slip, Outflow, Symmetry, and Lysmer-Kuhlemeyer Non-Reflecting Dashpots identically to <code>DomainMesh3D</code>.</li>
                </ul>
            </div>
        `
    },

    'CFDSolver3D': {
        type: 'CFDSolver3D',
        title: '3D Multi-Material CFD Solver',
        category: '3D Multi-Material CFD',
        shortDesc: '3D High-order compressible Euler solver with multi-material JWL and shock-capturing schemes.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>CFDSolver3D</strong> node executes 3D multi-material compressible Euler simulation on uniform Cartesian grids. Capable of simulating complex 3D blast waves, urban canyon diffraction, solid obstacle interactions via Immersed Boundary Method, and high-fidelity fluid-structure coupling.</p>
            </div>
        `
    },

    'Telemetry3DViewport': {
        type: 'Telemetry3DViewport',
        title: '3D Interactive Viewport & Visualizer',
        category: 'Telemetry & Diagnostics',
        shortDesc: 'Real-time WebGPU/Canvas 3D interactive volumetric viewport for fluid slices, FEM meshes, and MPM particles.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>Telemetry3DViewport</strong> node provides a high-performance 3D visualizer running in a dedicated Web Worker. Renders interactive orthogonal fluid slices, 3D solid CAD obstacles, deformable FEM structural meshes, and MPM particle swarms with advanced PBR lighting, SSAO, and colormaps.</p>
            </div>
        `
    },

    'STLGeometry': {
        type: 'STLGeometry',
        title: 'STL CAD Surface Boundary',
        category: 'Boundary & CAD Geometry',
        shortDesc: 'Loads 3D STL surface meshes for solid obstacle Immersed Boundary Method (IBM) rasterization.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>STLGeometry</strong> node imports standard 3D STL CAD surface meshes to represent complex rigid solid obstacles (buildings, vehicles, blast walls, terrain) in 3D CFD via the Immersed Boundary Method (IBM).</p>
            </div>
        `
    },

    'PrimitiveGeometry3D': {
        type: 'PrimitiveGeometry3D',
        title: '3D Analytic Primitive Solid Geometry',
        category: 'Boundary & CAD Geometry',
        shortDesc: 'Defines analytic CSG solid primitives (boxes, cylinders, spheres, wedges) for IBM obstacles.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>PrimitiveGeometry3D</strong> node allows users to construct complex 3D solid obstacles using analytic Constructive Solid Geometry (CSG) primitives (Boxes, Cylinders, Spheres, Cones, Wedges) with additive and subtractive boolean operations.</p>
            </div>
        `
    },

    'MPMDomain2D': {
        type: 'MPMDomain2D',
        title: '2D Material Point Method Domain',
        category: 'Lagrangian MPM Solid Mechanics',
        shortDesc: '2D MPM particle dynamics solver settings, transfer schemes (GIMP/BSpline), and velocity schemes.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>MPMDomain2D</strong> node configures the 2D Material Point Method particle solver. Simulates extreme solid deformation, fracture fragmentation, high-velocity projectile penetration, and fluid-structure interaction with zero mesh tangling.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Inputs & Upstream Connections</div>
                <ul>
                    <li><strong>Grid (mesh):</strong> Connects from <code>DomainMesh2D</code> to specify the background grid dimensions and cell size.</li>
                    <li><strong>MPM Objects (objects):</strong> Connects from one or more <code>MPMObject2D</code> nodes.</li>
                    <li><strong>Detonators (detonator, optional):</strong> Connects from one or more <code>DetonatorLocation</code> nodes for multi-point hot-spot initiation.</li>
                </ul>
            </div>
        `
    },

    'MPMDomain3D': {
        type: 'MPMDomain3D',
        title: '3D Material Point Method Domain',
        category: 'Lagrangian MPM Solid Mechanics',
        shortDesc: '3D MPM particle dynamics solver settings, transfer schemes (GIMP/BSpline), and 2nd-order Leapfrog integration.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>MPMDomain3D</strong> node executes 3D Material Point Method continuum particle dynamics. Seamlessly models hyper-velocity impact, ductile tearing, ceramic shattering, and explosive detonation on CPU or CUDA GPU backends.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Governing Physics & DEM Contact</div>
                <p>The solver integrates continuum Cauchy momentum conservation across moving Lagrangian material points and an Eulerian background Cartesian grid:</p>
                <ul>
                    <li><strong>Particle-to-Grid (P2G) & Grid-to-Particle (G2P):</strong> Transferred via APIC (Affine Particle-In-Cell) or FLIP/PIC velocity schemes with 2nd-order Symplectic Leapfrog time integration.</li>
                    <li><strong>Discrete Element Method (DEM) Contact Barrier:</strong> An optional sub-grid kinematic impulse contact model resolves inter-particle collisions between distinct bodies (e.g. expanding gaseous detonation products versus casing walls, or high-velocity fragment debris). Momentum is conserved exactly (p.m × Δv_p + q.m × Δv_q = 0) with zero stiff penalty springs, ensuring unconditional stability without reducing the solver CFL timestep.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Inputs & Upstream Connections</div>
                <ul>
                    <li><strong>Grid (mesh):</strong> Connects from <code>DomainMesh3D</code> to specify the background Cartesian grid dimensions, cell size, and boundary conditions.</li>
                    <li><strong>MPM Objects (objects):</strong> Connects from one or more <code>MPMObject3D</code> nodes representing solid bodies, projectiles, or explosive charges.</li>
                    <li><strong>Detonators (detonator, optional):</strong> Connects from one or more <code>DetonatorLocation3D</code> nodes to provide multi-point hot-spot ignition for energetic materials utilizing the <strong>CREST Reactive Burn + Davis EOS</strong> model.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Outputs & Downstream Connections</div>
                <ul>
                    <li><strong>Telemetry (telemetry):</strong> Streams particle states, stresses, and field variables to <code>Telemetry3DViewport</code> or <code>TelemetryText</code>.</li>
                    <li><strong>MPM State (mpm_out):</strong> Connects to <code>FSICoupler3D</code> for coupled fluid-structure interaction simulations.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Key Parameter Tuning Guide</div>
                <ul>
                    <li><code>enable_impact_welding</code>: Enables thermo-mechanical fusion bonding in Multi-Velocity (Bardenhagen) contact and solid-state sintering healing when interface homologous temperature or plastic strain exceeds bonding thresholds.</li>
                    <li><code>enable_frictional_heating</code>: Converts kinetic energy dissipated during multi-velocity contact and Coulomb friction into interfacial thermal energy.</li>
                    <li><code>enable_thermal_conduction</code>: Enables grid-mediated Fourier thermal diffusion so molten interface layers quench into adjacent cold bulk metal and recover solid shear strength.</li>
                    <li><code>enable_dem_contact</code>: Toggle to unconditionally prevent gaseous detonation products or high-velocity debris from tunneling through solid structures.</li>
                    <li><code>dem_contact_mode</code>: Multi-scenario interaction mode ('Gas-Solid Only' for cased explosives; 'Ballistic Impacts & Gas' for projectiles, armor impacts, and shrapnel; 'All Dynamic Contacts' for general multi-body collisions).</li>
                    <li><code>dem_velocity_threshold</code>: Minimum closing speed (default 1.0 m/s) to trigger DEM impulse. Prevents static CAD boundaries at rest from experiencing artificial explosive shocks at t = 0.</li>
                    <li><code>dem_friction</code>: Coulomb friction coefficient (default 0.20) for tangential shearing between contacting particles.</li>
                    <li><code>dem_restitution</code>: Normal restitution coefficient (default 0.0 for inelastic explosive impact; 1.0 for elastic bouncing).</li>
                    <li><code>dem_contact_scale</code>: Geometric sphere radius multiplier (default 1.0; increase to 1.10 - 1.50 for impenetrable barriers with stabilized pairwise impulse damping).</li>
                </ul>
            </div>
        `
    },

    'MPMObject2D': {
        type: 'MPMObject2D',
        title: '2D MPM Solid Object',
        category: 'Lagrangian MPM Solid Mechanics',
        shortDesc: '2D MPM Primitive Object defining geometry shape, position, per-object PPC discretization, initial velocities, and material binding.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>MPMObject2D</strong> node defines a discrete 2D deformable solid body represented by Lagrangian material points. It specifies shape geometry (Rectangle, Circle), initial position, linear and angular velocities, per-object particle discretization density (PPC), and constitutive material bindings.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Governing Physics & Discretization</div>
                <p>During model initialization, the solid geometry is discretized into discrete material points within the Eulerian background grid cells. The particle sampling density is governed by the per-object <code>ppc</code> parameter:</p>
                <ul>
                    <li><strong>Per-Object Resolution (PPC):</strong> Sets the number of particles per cell for this specific object (e.g., 4 PPC = 2×2, 9 PPC = 3×3, 16 PPC = 4×4). This allows fine features or critical bodies to be discretized at higher resolution than surrounding objects.</li>
                    <li><strong>Particle Volume & Mass:</strong> Particle volume is computed as <code>Vp = (dx × dy) / ppc</code>, and particle mass as <code>mp = Vp × ρ</code>.</li>
                    <li><strong>Seeding Layout:</strong> Supports Cartesian grid seeding or Hexagonal close-packing to reduce directional lattice bias.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Inputs & Upstream Connections</div>
                <ul>
                    <li><strong>Material (material):</strong> Connects to a <code>Material</code> node providing density, elastic moduli, yield stress, hardening, and failure models.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Outputs & Telemetry</div>
                <ul>
                    <li><strong>Object Spec (out):</strong> Connects to the <code>objects</code> port of an <code>MPMDomain2D</code> node.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Key Parameter Tuning Guide</div>
                <ul>
                    <li><code>ppc</code>: Particle density per cell (default 4). Use 9 or 16 for high-curvature circular boundaries or intense shear deformation.</li>
                    <li><code>particle_distribution</code>: Choose Cartesian, Hexagonal, Jittered (Voronoi-weighted stratified random), or BlueNoise (2-stage hyperuniform periodic relaxation with clipped Voronoi volume/centroid quadrature) to eliminate axis-aligned fracture bias while preserving smooth P2G nodal mass uniformity.</li>
                    <li><code>boundary_filling</code>: Choose Partial to align boundary Voronoi centroids and capture exact fractional boundary volumes or Stairstepped to retain raw torus/grid coordinates with clipped Voronoi volumes.</li>
                </ul>
            </div>
        `
    },

    'MPMObject3D': {
        type: 'MPMObject3D',
        title: '3D MPM Solid Object',
        category: 'Lagrangian MPM Solid Mechanics',
        shortDesc: '3D MPM Continuum Solid Object defining geometry, per-object PPC discretization, initial velocities, and material bindings.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>MPMObject3D</strong> node instantiates a 3D deformable solid body discretized into Lagrangian material points. Supports Box, Cylinder, Sphere, and STL CAD surface geometry sources with independent per-object particle resolution (PPC).</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Governing Physics & Discretization</div>
                <p>The continuous body volume is seeded with Lagrangian material points that carry mass, momentum, deformation gradient, and constitutive state history:</p>
                <ul>
                    <li><strong>Per-Object Resolution (PPC):</strong> Controls the number of particles per cell for this specific body (e.g., 8 PPC = 2×2×2, 27 PPC = 3×3×3, 64 PPC = 4×4×4). High-stress components (such as projectiles or casing shells) can be seeded at 27 or 64 PPC while bulky background structures remain at 8 PPC to conserve VRAM.</li>
                    <li><strong>Particle Volume & Mass:</strong> Nominal particle volume is <code>Vp = (dx × dy × dz) / ppc</code>; under Jittered and BlueNoise seeding, each particle receives its exact sub-voxel Voronoi cell volume <code>V0</code> (clipped to the analytical/STL surface) and scaled GIMP support half-lengths <code>lp = 0.5 × dp × cbrt(V0 / Vp)</code>.</li>
                    <li><strong>CAD Surface Voxelization:</strong> For STL meshes, ray-casting or winding-number solid-angle integration voxelizes the watertight interior into particles according to the object's specific PPC spacing.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Inputs & Upstream Connections</div>
                <ul>
                    <li><strong>Material (material):</strong> Connects to a <code>Material</code> node defining constitutive equations (Hypoelastic, Johnson-Cook, Mie-Grüneisen, CREST, Davis, etc.).</li>
                    <li><strong>STL Geometry (stl):</strong> Optional connection to an <code>STLGeometry</code> node providing triangle surface CAD data.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Outputs & Telemetry</div>
                <ul>
                    <li><strong>Object Spec (out):</strong> Connects to the <code>objects</code> port of an <code>MPMDomain3D</code> node.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Key Parameter Tuning Guide</div>
                <ul>
                    <li><code>ppc</code>: Particles per cell (default 8). Select 27 (3×3×3) or 64 (4×4×4) for thin projectile penetrators or fragile fragmenting casings.</li>
                    <li><code>shape_type</code>: Box, Sphere, Cylinder, or STL CAD mesh.</li>
                    <li><code>particle_distribution</code>: Cartesian, Hexagonal, Jittered (Voronoi-weighted stratified random), or BlueNoise (hyperuniform periodic relaxation with clipped Voronoi quadrature, recommended for smooth continuum deformation and isotropic fracture).</li>
                    <li><code>voxelization_method</code>: Watertight raycasting or generalized solid-angle winding number for complex CAD files.</li>
                </ul>
            </div>
        `
    },

    'SPHDomain3D': {
        type: 'SPHDomain3D',
        title: '3D Meshless ALE-Riemann SPH Domain',
        category: 'Meshless SPH Particle Dynamics',
        shortDesc: '100% grid-free 3D Arbitrary Lagrangian-Eulerian (ALE) & Total-Lagrangian Godunov-SPH solver with HLLC Riemann shock capturing, adaptive smoothing length, and 2nd/3rd-order time integration.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview &amp; Role</div>
                <p>The <strong>SPHDomain3D</strong> node executes purely meshless 3D Smoothed Particle Hydrodynamics (SPH) on CPU or CUDA GPU architectures with <strong>zero Eulerian background grid allocation</strong>. It resolves extreme multi-phase density ratios (1000:1 explosive gas-to-steel and water-to-air), hyper-velocity ballistic penetration, ductile spallation, reactive explosive burn (JWL, Lee-Tarver, CREST-Davis), and free-air fragment flyout across unbounded domains.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Governing Physics &amp; Formulations</div>
                <p>Integrates the conservative Arbitrary Lagrangian-Eulerian (ALE) Vila-Godunov SPH equations over moving quadrature volumes <code>Ω_i</code> with smoothing length <code>h_i = η · (m_i / ρ_i)^(1/3)</code>:</p>
                <div class="node-doc-code">d(Ω_i · U_i)/dt = - Σ_j Ω_i · Ω_j · 2 · F*_HLLC(U_i, U_j, n_ij, v_frame) · (L_i⁻¹ · ∇W_ij) + Ω_i · S_i</div>
                <ul>
                    <li><strong>Smoothing Kernels &amp; Renormalization:</strong> Pairing-free <code>Wendland C2</code> / <code>Wendland C4</code> or <code>Cubic Spline</code> kernels with <code>Randles-Libersky</code> 3×3 moment-matrix gradient correction <code>L_i⁻¹</code> for exact 1st-order linear consistency up to free surfaces.</li>
                    <li><strong>Riemann Shock Capturing:</strong> Multi-phase impedance-weighted <code>Gamma-Riemann HLLC</code>, linearized <code>Acoustic Riemann</code>, or classic <code>Monaghan AV</code> dissipation without post-step heuristic state clamps.</li>
                    <li><strong>Hybrid ALE &amp; Total-Lagrangian Kinematics:</strong> Supports <code>ALE Shift</code> (Fickian particle-shifting regularization), pure <code>Lagrangian</code>, fixed <code>Eulerian</code>, and reference-configuration <code>Total Lagrangian (TL-SPH)</code> (with per-body overrides via <code>SPHObject3D.ale_mode_override</code>).</li>
                    <li><strong>High-Order Time Integration &amp; Spatial Indexing:</strong> Defaults to 2nd-order <code>Symplectic Leapfrog</code> (or <code>SSP-RK2</code> / <code>SSP-RK3</code>) with 64-bit Morton Z-order spatial sorting for coalesced GPU warp execution.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Inputs &amp; Upstream Connections</div>
                <ul>
                    <li><strong>SPH / Particle Objects (<code>objects</code>):</strong> Connects from one or more <code>SPHObject3D</code> (and/or compatible <code>MPMObject3D</code>) nodes defining solid bodies, fluids, or explosive charges.</li>
                    <li><strong>Domain Bounds (<code>mesh</code>, optional):</strong> Optionally connects from <code>DomainMesh3D</code> or <code>SparseDomainMesh3D</code> to supply explicit bounding-box walls/truncation planes and baseline <code>cell_size</code>; when omitted, bounds are inferred automatically from connected bodies with zero grid memory.</li>
                    <li><strong>Detonators (<code>detonator</code>, optional):</strong> Connects from one or more <code>DetonatorLocation3D</code> nodes for multi-point programmed or reactive burn initiation.</li>
                    <li><strong>Contact Couplers (<code>couplers</code>, optional):</strong> Connects from <code>MPMContactCoupler3D</code> to weld multiple bodies into a shared velocity group while maintaining frictional contact against unbonded bodies.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Outputs &amp; Telemetry</div>
                <ul>
                    <li><strong>Telemetry (<code>telemetry</code>):</strong> Streams live 3D particle positions, velocities, pressures, von Mises stresses, plastic strains, damage, and smoothing lengths directly to <code>Telemetry3DViewport</code>, <code>VirtualGauges</code>, <code>VTKOutput</code>, and <code>TelemetryText</code>.</li>
                    <li><strong>SPH State (<code>sph_out</code>):</strong> Exposes meshless particle continuum state for downstream diagnostics and multi-physics pipelines.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Key Parameter Tuning Guide</div>
                <ul>
                    <li><code>particle_spacing</code> &amp; <code>ppc</code>: Set <code>particle_spacing &gt; 0</code> (e.g. <code>0.0025 m</code>) for direct meshless spacing <code>Δx_p</code>, or leave at <code>0.0</code> to derive <code>Δx_p = cell_size / cbrt(ppc)</code>.</li>
                    <li><code>h_factor</code>: Keep between <code>1.25</code> and <code>1.40</code> (default <code>1.30</code>) with <code>Wendland C2</code> for optimal accuracy-to-neighbor-count efficiency.</li>
                    <li><code>flux_scheme</code>: Use <code>Gamma-Riemann HLLC</code> for cased explosives, UNDEX, and high-impedance interfaces; use <code>Acoustic Riemann</code> for weakly compressible fluids and elastic solids.</li>
                    <li><code>enable_gas_splitting</code> &amp; <code>split_capacity_factor</code>: Enable for large-standoff detonation gas expansion so expanding JWL product particles split conservatively when <code>h / h₀ &gt; split_ratio</code>.</li>
                </ul>
            </div>
        `
    },

    'SPHObject3D': {
        type: 'SPHObject3D',
        title: '3D Meshless SPH Continuum Body',
        category: 'Meshless SPH Particle Dynamics',
        shortDesc: '3D meshless SPH continuum solid, fluid, or energetic body supporting Box/Sphere/Cylinder/STL geometry, per-body ALE/TL-SPH kinematics override, and rigid/fixed constraints.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview &amp; Role</div>
                <p>The <strong>SPHObject3D</strong> node defines a 3D deformable solid, compressible fluid, geomaterial, or high-explosive body discretized into meshless SPH particles. It shares full constitutive compatibility with all 24 <code>Material</code> formulations while adding SPH-specific per-body kinematics overrides (<code>ale_mode_override</code>) and rigid/fixed boundary flags.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Governing Physics &amp; Formulations</div>
                <p>Seeds continuum volumes with initial quadrature volume <code>V_p = Δx_p³</code>, rest mass <code>m_p = ρ₀ · V_p</code>, and smoothing length <code>h₀ = h_factor · Δx_p</code>:</p>
                <ul>
                    <li><strong>Seeding &amp; CAD Voxelization:</strong> Supports <code>Hexagonal</code> (HCP close-packed), <code>Cartesian</code>, <code>Jittered</code>, and <code>BlueNoise</code> Voronoi-weighted particle distributions across analytic primitives and watertight/winding-number STL CAD meshes.</li>
                    <li><strong>Per-Body ALE / Total-Lagrangian Override:</strong> Allows a structural casing or target plate to run in tensile-instability-free <code>Total Lagrangian (TL-SPH)</code> reference coordinates while an adjacent explosive charge or water column evolves in <code>ALE Shift</code> Eulerian-Lagrangian coordinates.</li>
                    <li><strong>Rigid &amp; Fixed Wall Support:</strong> Setting <code>is_fixed = true</code> creates Adami-Hu-Adams pressure-extrapolated stationary wall particles; setting <code>is_rigid = true</code> integrates 6-DOF rigid-body dynamics under net SPH contact tractions.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Inputs &amp; Upstream Connections</div>
                <ul>
                    <li><strong>Material (<code>material</code>):</strong> Mandatory connection to a <code>Material</code> node supplying EOS and constitutive strength/damage parameters (metals, concrete, ceramics, foams, soils, Tait water, or JWL/Lee-Tarver/CREST explosives).</li>
                    <li><strong>STL Geometry (<code>stl</code>, optional):</strong> Connects from an <code>STLGeometry</code> node when <code>shape_type = STL</code>.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Outputs &amp; Telemetry</div>
                <ul>
                    <li><strong>Object Spec (<code>out</code>):</strong> Connects to the <code>objects</code> port of <code>SPHDomain3D</code> (or via <code>MPMContactCoupler3D</code> for bonded shared-velocity assemblies) and renders live 3D geometry previews in the viewport.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Key Parameter Tuning Guide</div>
                <ul>
                    <li><code>ppc</code>: Per-object resolution override (<code>0</code> inherits domain <code>ppc</code> / <code>particle_spacing</code>; set <code>27</code> or <code>64</code> to locally refine thin casings or liners).</li>
                    <li><code>ale_mode_override</code>: Leave as <code>Inherit</code> to use the domain default, or select <code>Total Lagrangian (TL-SPH)</code> for intact elastoplastic structural parts prior to fragmentation.</li>
                    <li><code>velocity_group</code>: Keep <code>Independent (Auto)</code> for frictional multi-body contact, or assign a shared <code>Bonded Group A..F</code> tag to weld adjacent dissimilar materials together.</li>
                    <li><code>is_rigid</code> &amp; <code>is_fixed</code>: Enable <code>is_fixed</code> for stationary containment vessels/anvils or <code>is_rigid</code> for undeformable flyers and impactors.</li>
                </ul>
            </div>
        `
    },

    'FSICoupler2D': {
        type: 'FSICoupler2D',
        title: '2D Fluid-Structure Interaction Coupler',
        category: 'Fluid-Structure Interaction',
        shortDesc: 'Two-way dynamic coupling between 2D Eulerian CFD gas dynamics and 2D Lagrangian MPM solid particles.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>FSICoupler2D</strong> node establishes two-way fluid-structure interaction between Eulerian CFD gas dynamics and Lagrangian MPM particles. Fluid pressures apply surface loads onto solid particles, while moving solid boundaries displace and compress fluid cells. In coupled models, this node serves as the authoritative single source of truth for the coupled CFL Courant factor.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Governing Physics & Formulations</div>
                <p>Computes synchronized coupled timesteps: Δt_coupled = min(Δt_solid, Δt_fluid), ensuring exact stability across the fluid-solid boundary.</p>
            </div>
        `
    },

    'FSICoupler3D': {
        type: 'FSICoupler3D',
        title: '3D MPM Fluid-Structure Coupler',
        category: 'Fluid-Structure Interaction',
        shortDesc: 'Two-way dynamic coupling between 3D Eulerian CFD blast dynamics and 3D Lagrangian MPM particles.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>FSICoupler3D</strong> node couples 3D Eulerian finite-volume CFD fluid grids with 3D Lagrangian MPM particles on the shared compute device (CPU or CUDA GPU). It provides a unified, single point of configuration for the coupled timestep and CFL Courant stability factor.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Governing Physics & Formulations</div>
                <p>Implements two-way staggered explicit coupling with conservative pressure boundary transmission and adaptive timestep ramping.</p>
            </div>
        `
    },

    'MPMContactCoupler3D': {
        type: 'MPMContactCoupler3D',
        title: '3D MPM Bardenhagen Contact Coupler',
        category: 'Lagrangian MPM Particle Dynamics',
        shortDesc: 'Couples a group of 3D MPM parts into a shared Single-Velocity continuum assembly while preserving Bardenhagen Multi-Velocity contact against all other parts.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>MPMContactCoupler3D</strong> ("Bardenhagen Coupler") node enables hybrid <strong>Single-Velocity + Multi-Velocity (Bardenhagen)</strong> simulations in 3D MPM. While uncoupled MPM parts interact via separable Bardenhagen Coulomb contact on independent velocity fields, any group of <strong>MPMObject3D</strong> parts wired into a Bardenhagen Coupler (or assigned to its Bonded Group tag) are merged into a single shared grid velocity field.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Governing Physics & Formulations</div>
                <p>Each coupled part retains its own constitutive material model and state history (<code>p.object_id</code> -> <code>m_material_tables[obj_id]</code>), allowing dissimilar materials (such as a steel liner bonded to a concrete wall, or an explosive charge bonded to a metal casing) to share a continuous nodal velocity field (<code>p.material_id = m_group</code>) during P2G and G2P without internal slip or separation. Meanwhile, the bonded assembly interacts with all external parts and groups via Bardenhagen normal non-penetration and Coulomb friction.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Inputs & Upstream Connections</div>
                <p>Connect two or more <strong>MPMObject3D</strong> nodes to the <code>objects</code> port, and optionally wire the coupler output to the target <strong>MPMDomain3D</strong> node (or assign parts directly via the 1-click chips in the Pipeline Browser).</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Outputs & Telemetry</div>
                <p>Emits velocity field partition mappings (<code>obj_to_mat</code>) to the 3D MPM solver during initialization. Compact multi-material slot storage automatically treats internal nodes of the bonded group as fast single-material nodes.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Key Parameter Tuning Guide</div>
                <ul>
                    <li><code>coupler_mode</code>: Set to <code>Bonded (Single-Velocity)</code> to lock connected parts into a shared velocity field, or <code>Independent (Bardenhagen)</code> to temporarily unbond them without deleting wires.</li>
                    <li><code>coupler_group_tag</code>: Links the coupler node with the <code>velocity_group</code> tag on <strong>MPMObject3D</strong> nodes (<code>Bonded Group A</code> through <code>Bonded Group F</code>).</li>
                </ul>
            </div>
        `
    },

    'FEMDomain3D': {
        type: 'FEMDomain3D',
        title: '3D Explicit FEM Solver Domain',
        category: 'Lagrangian FEM Structural Dynamics',
        shortDesc: '3D Explicit Lagrangian FEM structural dynamics solver supporting Hex8 and Tet4-ANP solid elements, cohesive node-splitting fragmentation, energetic reactive burn, contact, and erosion.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>FEMDomain3D</strong> node executes 3D explicit Lagrangian finite-element structural and energetic dynamics. It supports arbitrary unstructured finite-element topologies including Hex8 solid elements, locking-free 2-pass <strong>Tet4-ANP</strong> (Bonet-Burton Average Nodal Pressure) tetrahedral elements, Timoshenko/Hughes-Liu beams, truss reinforcement, and <strong>Topological Cohesive Facet Node-Splitting</strong> for grid-free shattering and fragmentation. Pure FEM models operate directly on unstructured finite element meshes without requiring an Eulerian Cartesian background grid.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Inputs & Upstream Connections</div>
                <p>Connect structural or energetic meshes from <strong>LSDynaImporter3D</strong>, parametric/STL parts from <strong>FEMObject3D</strong>, or discrete beams/rebars to the <em>Structural Mesh / Parts</em> input. Connect <strong>DetonatorLocation3D</strong> nodes to the <code>detonator</code> port to initiate programmed or reactive burn (JWL, Lee-Tarver, CREST) in explosive FEM parts.</p>
            </div>
        `
    },

    'FEMObject3D': {
        type: 'FEMObject3D',
        title: '3D FEM Structural Body',
        category: 'Lagrangian FEM Structural Dynamics',
        shortDesc: '3D FEM Hexahedral (Hex8) or Tetrahedral (Tet4-ANP) solid/energetic body defining geometry generator, STL meshing, boundary constraints, and material bindings.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>FEMObject3D</strong> node defines a 3D structural or energetic body discretized into 8-node hexahedral (<code>Hex8</code>) or 4-node Average Nodal Pressure tetrahedral (<code>Tet4_ANP</code>) solid elements. Supports parametric Box, Plate, and Cylinder generators, watertight STL surface tetrahedralization, and imported LS-DYNA keyword meshes.</p>
            </div>
        `
    },

    'FEMBeam3D': {
        type: 'FEMBeam3D',
        title: '3D FEM Structural Beam Framework',
        category: 'Lagrangian FEM Structural Dynamics',
        shortDesc: '3D structural beam elements supporting axial tension/compression, bending moments, and plastic hinge yield.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>FEMBeam3D</strong> node models structural steel and reinforced concrete frame members using 2-node Timoshenko/Euler-Bernoulli beam formulations with 6 degrees of freedom per node. It captures axial, shear, torsional, and bending responses under high-rate blast loading.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Outputs & Telemetry</div>
                <p>Computes axial force, shear resultant, bending moments (M_y, M_z), and effective plastic strain across integration points.</p>
            </div>
        `
    },

    'FEMRebar3D': {
        type: 'FEMRebar3D',
        title: '3D Embedded Rebar Reinforcement',
        category: 'Lagrangian FEM Structural Dynamics',
        shortDesc: 'Embedded 1D tension-compression reinforcement steel strands kinematic-coupled to host concrete solid elements.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>FEMRebar3D</strong> node models embedded steel rebar cages inside concrete solid elements without requiring conformal meshing. Bond-slip kinematics and tension-stiffening transfer loads directly between concrete and reinforcement bars.</p>
            </div>
        `
    },

    'Obstacle': {
        type: 'Obstacle',
        title: 'Rigid Obstacle Geometry',
        category: 'CFD Geometry & Boundary Obstacles',
        shortDesc: 'Immersed boundary geometric obstacle blocking fluid flow and reflecting shock waves.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>Obstacle</strong> node defines rigid constructive solid geometry primitives (boxes, cylinders, spheres) that act as zero-velocity reflecting immersed boundaries in the CFD Eulerian domain.</p>
            </div>
        `
    },

    'Obstacle3D': {
        type: 'Obstacle3D',
        title: '3D CSG Obstacle Geometry',
        category: 'CFD Geometry & Boundary Obstacles',
        shortDesc: '3D immersed constructive solid geometry obstacle reflecting Eulerian blast waves and sampling surface pressure.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>Obstacle3D</strong> node defines 3D immersed boundary primitives (boxes, cylinders, spheres, wedges) that reflect shock fronts and record surface blast overpressure and impulse histories.</p>
            </div>
        `
    },

    'LSDynaImporter3D': {
        type: 'LSDynaImporter3D',
        title: 'LS-DYNA Keyword File Importer (*.k)',
        category: 'Structural Mechanics',
        shortDesc: 'Imports hexahedral/shell mesh topologies, section properties, and material definitions into 3D FEM.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>LSDynaImporter3D</strong> node parses standard LS-DYNA Keyword decks (*.k, *.key, *.dyn) to import industrial structural meshes, complex part assemblies, and material assignments directly into the 3D FEM solver. It supports interactive component inspection, material remapping, entity set definition, boundary condition modification, and exploded-view 3D visualization via the FEM Preprocessor modal.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Governing Physics & Formulations</div>
                <p>Supports 8-node under-integrated hexahedral solids with Flanagan-Belytschko stiffness/viscous hourglass control, 4-node Belytschko-Tsay shell formulations with through-thickness Gauss integration, and Timoshenko 3D structural beams / 1D axial trusses. Ingested nodes and elements are integrated using 2nd-order symplectic central difference time marching with adaptive acoustic wave timestepping.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Inputs & Upstream Connections</div>
                <p>Optionally connect canvas <strong>Material</strong> nodes (e.g. Johnson-Cook, Concrete RHT, or Hypoelastic) to the <code>material</code> port to dynamically assign constitutive properties to individual components without editing the raw keyword file.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Outputs & Telemetry</div>
                <p>Emits structural mesh geometry, element connectivity, nodal coordinates, and boundary condition fixity flags to downstream <strong>FEMDomain3D</strong> or <strong>FEMFSICoupler3D</strong> nodes.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Key Parameter Tuning Guide</div>
                <p>Use the <strong>⚡ Open FEM Model Setup...</strong> button in the property inspector to launch the 3D Preprocessor. You can toggle component visibility, suppress parts from solver execution, configure Single Point Constraints (SPCs), assign initial velocities, and inspect internal geometry with the radial exploded view slider.</p>
            </div>
        `
    },

    'FEMFSICoupler3D': {
        type: 'FEMFSICoupler3D',
        title: '3D FEM Fluid-Structure Coupler',
        category: 'Fluid-Structure Interaction',
        shortDesc: 'Two-way conservative coupling between 3D Eulerian CFD fluid grids and 3D Lagrangian FEM structural elements.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>FEMFSICoupler3D</strong> node executes high-fidelity conservative two-way fluid-structure coupling between 3D Eulerian CFD and 3D Lagrangian FEM structures using Separating Axis Theorem (SAT) cut-cell aperture rasterization, 2x2 Gauss quadrature pressure integration, and fracture erosion venting.</p>
            </div>
        `
    },

    'MarineHarbourDomain': {
        type: 'MarineHarbourDomain',
        title: 'Marine Harbour & UNDEX Domain',
        category: 'Fluid-Structure Interaction',
        shortDesc: 'Multi-scale underwater explosion domain coupling Eulerian CFD water/air, Lagrangian MPM water sleeve & casing, and Hex8 FEM seabed.',
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">Overview & Role</div>
                <p>The <strong>MarineHarbourDomain</strong> manages coupled underwater blast dynamics (UNDEX) across multiple physical zones: atmospheric air, hydrostatic seawater column, near-field Lagrangian MPM water sleeve, high-pressure explosive casing, and elastoplastic geotechnical seabed foundation.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Governing Physics & Formulations</div>
                <p>Integrates 3-zone closed-form hydrostatic/geostatic equilibrium, compressible Tait equation of state for water, Jones-Wilkins-Lee (JWL) explosive gas expansion, and Drucker-Prager sediment plasticity coupled to 1-point reduced integration Hex8 solid elements with Flanagan-Belytschko hourglass control.</p>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Inputs & Upstream Connections</div>
                <ul>
                    <li>Background structured grid (DomainMesh3D)</li>
                    <li>Atmospheric air material (Ideal Gas) and Seawater (Tait EOS)</li>
                    <li>Explosive charge or pressurized casing core</li>
                    <li>Geotechnical foundation (MPM crater / Hex8 FEM seabed)</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Zonal Boundary Architecture &amp; Quiet Ports</div>
                <p>Because acoustic impedances differ by over 3,600:1 across atmospheric air, seawater, and geotechnical seabed, outer truncation boundaries must be zonally stratified:</p>
                <ul>
                    <li><strong>Atmospheric Sky (Z-Max):</strong> Set to <code>Transmitting</code> (Characteristic Riemann Outflow) to allow explosive fireballs, cavity venting, and acoustic air shocks to radiate into the atmosphere without artificial ceiling reflection.</li>
                    <li><strong>Lateral Perimeter (X &amp; Y):</strong> Set to <code>Transmitting</code> (Zonal Multi-Physics Radiation). The solver automatically evaluates Riemann fluid outflow across the air and seawater column, and Lysmer-Kuhlemeyer viscous dashpots across the sediment strata. Set to <code>Reflecting</code> only for rigid quayside walls or closed testing tanks.</li>
                    <li><strong>Deep Bedrock Base (Z-Min):</strong> Set to <code>Lysmer</code> (Viscous Absorbing Bedrock) to absorb downward-traveling seismic body waves (P/S waves) into the geological half-space. Set to <code>Reflecting</code> for rigid basement floors.</li>
                    <li><strong>Internal Physical Interfaces:</strong> Free surface (<code>z = water_surface_z</code>) acts as a pressure-release boundary (R ≈ -1.0) with cavitation pressure floor clamp; mudline (<code>z = seabed_surface_z</code>) preserves normal traction continuity while radiating Scholte interface waves.</li>
                </ul>
            </div>
            <div class="node-doc-section">
                <div class="node-doc-heading">Key Parameters & Tuning Guide</div>
                <ul>
                    <li><code>undex_coupling_method</code>: Selects between LocalCurvedDAA, HighFidelityCFD, and ZonalHybrid_MPM_FV_FEM.</li>
                    <li><code>water_discretization_mode</code>: Discretization architecture for the water column: Pure_FV (shockwaves and bubbles propagate seamlessly on Eulerian CFD grid with exact conservation) or LPTP_Phase_Tracking_Sleeve.</li>
                    <li><code>water_surface_z</code> &amp; <code>seabed_surface_z</code>: Vertical elevations defining the stratified air-water and water-seabed interfaces.</li>
                    <li><code>nearfield_sleeve_radius</code>: Radial boundary separating the Lagrangian MPM droplet/plume zone from the far-field Eulerian grid.</li>
                    <li><code>seabed_mesh_type</code>: Discretization mode for the seabed (Pure_FV allows shockwaves to penetrate directly into mud without solid wall freezing; Hybrid MPM Crater + FEM Far-Field; Full_Domain_MPM; or Pure_Hex8_FEM).</li>
                    <li><code>crater_bed_width</code> &amp; <code>crater_bed_depth</code>: Lateral dimensions and vertical penetration depth for the local seabed crater MPM soil box beneath the charge.</li>
                </ul>
            </div>
        `
    }
};

// ============================================================================
// 3. RETRIEVAL HELPERS & POPOVER MANAGEMENT
// ============================================================================

export function getSolverScope(key: string, nodeType?: string): SolverScope {
    if (nodeType === 'SPHDomain3D' || nodeType === 'SPHObject3D') {
        return 'SPH';
    }
    const def = PARAMETER_DEFINITIONS[key];
    if (def && def.solverScope) return def.solverScope;

    // Node-type specific inference
    if (nodeType === 'FEMDomain3D' || nodeType === 'FEMObject3D' || nodeType === 'LSDynaImporter3D') {
        return 'FEM';
    }
    if (nodeType === 'MPMDomain2D' || nodeType === 'MPMDomain3D' || nodeType === 'MPMObject2D' || nodeType === 'MPMObject3D' || nodeType === 'MPMContactCoupler3D') {
        return 'MPM';
    }
    if (nodeType === 'CFDSolver' || nodeType === 'CFDSolver2D' || nodeType === 'CFDSolver3D' || 
        nodeType === 'DomainMesh' || nodeType === 'DomainMesh2D' || nodeType === 'SparseDomainMesh2D' || nodeType === 'DomainMesh3D' || nodeType === 'SparseDomainMesh3D' || 
        nodeType === 'Charge1D' || nodeType === 'Charge2D' || nodeType === 'Charge3D' || 
        nodeType === 'DetonatorLocation' || nodeType === 'DetonatorLocation3D' ||
        nodeType === 'TriggerLocation' || nodeType === 'TriggerLocation3D') {
        return 'FV';
    }
    if (nodeType === 'FSICoupler2D' || nodeType === 'FSICoupler3D') {
        return 'MPM+FV';
    }
    if (nodeType === 'FEMFSICoupler3D') {
        return 'FEM+FV';
    }

    // Material parameters key-based mapping
    const mpmOnlyKeys = [
        'transfer_scheme',
        'bardenhagen_grouping_policy', 'bardenhagen_initial_tie', 'velocity_group', 'coupler_mode', 'coupler_group_tag',
        'enable_failed_cohesion', 'failed_bulking_limit'
    ];
    if (mpmOnlyKeys.includes(key)) return 'MPM';

    const femOnlyKeys = [
        'erosion_source', 'enable_damage_erosion', 'max_damage', 'min_volume_ratio', 'max_volume_ratio',
        'enable_timestep_erosion', 'timestep_erosion_factor', 'hourglass_coeff', 'contact_search_method', 'contact_penalty_scale', 
        'friction_static', 'friction_kinetic', 'integration_scheme', 'hourglass_model', 
        'rebar_formulation', 'mpm_particles_per_failed_element', 'convert_failed_elements_to_mpm', 
        'enable_cohesive_splitting', 'element_topology',
        'material_heterogeneity', 'debris_velocity_smoothing', 'debris_clumping', 'debris_max_clump_size', 
        'random_seed', 'k_file'
    ];
    if (femOnlyKeys.includes(key)) return 'FEM';

    const fvOnlyKeys = [
        'atm_pressure', 'atm_temperature', 'gamma', 'ambient_o2_fraction',
        'composition', 'rho', 'detonation_energy', 'det_vel', 'jwl_A', 'jwl_B', 'jwl_R1', 'jwl_R2', 'jwl_omega',
        'afterburn_enabled', 'afterburn_energy', 'afterburn_fuel_fraction', 'afterburn_stoich_ratio', 'afterburn_ignition_temp', 'afterburn_tau_chem',
        'afterburn_c_edc', 'afterburn_tau_expansion', 'afterburn_ambient_o2_fraction',
        'ideal_gamma', 'ideal_R', 'ideal_rho_0', 'ideal_e_0', 'material_type'
    ];
    if (fvOnlyKeys.includes(key)) return 'FV';

    const mpmFvKeys = [
        'solid_model', 'burn_model', 'product_model',
        'davis_c0', 'davis_s1', 'davis_gamma0', 'davis_cv', 'davis_t0', 'davis_rho0',
        'davis_a', 'davis_b', 'davis_k', 'davis_vc', 'davis_pc', 'davis_q_det',
        'crest_b1', 'crest_c1', 'crest_m1', 'crest_b2', 'crest_c2', 'crest_c3', 'crest_m2', 'crest_s0', 'crest_s_threshold', 'crest_awe_K0s', 'crest_awe_A1', 'crest_awe_A2', 'crest_awe_A3', 'crest_awe_B1', 'crest_awe_B2', 'crest_awe_B3', 'crest_awe_fc', 'crest_awe_delta', 'crest_awe_Gamma1', 'crest_awe_Gamma2', 'crest_awe_gamma00', 'crest_awe_m', 'crest_awe_c0', 'crest_awe_c1', 'crest_awe_c2', 'crest_awe_c3', 'crest_awe_c6', 'crest_awe_c8', 'crest_awe_c9', 'crest_awe_c10', 'crest_awe_c11', 'crest_awe_c12', 'crest_awe_c13',
        'burn_zone_cells', 'tau_burn_min',
        'lt_I', 'lt_a', 'lt_b', 'lt_x', 'lt_G1', 'lt_c', 'lt_d', 'lt_y', 'lt_G2', 'lt_e', 'lt_g', 'lt_z',
        'lt_F_ig_max', 'lt_F_G1_max', 'lt_F_G2_min',
        'jwlr_A', 'jwlr_B', 'jwlr_R1', 'jwlr_R2', 'jwlr_omega', 'jwlr_Cv', 'jwlr_T0'
    ];
    if (mpmFvKeys.includes(key)) return 'MPM+FV';

    const mpmFemKeys = [
        'density', 'youngs_modulus', 'poissons_ratio', 'yield_stress', 'hardening_modulus',
        'cs_C', 'cs_P',
        'failure_strain', 'tensile_failure_stress', 'cohesive_fracture_energy', 'directional_crack_band', 'nonlocal_radius',
        'enable_strain_erosion', 'erosion_strain', 'enable_stress_erosion', 'erosion_stress',
        'jc_A', 'jc_B', 'jc_n', 'jc_C', 'jc_m', 'jc_eps0_dot', 'T_melt', 'T_room', 'Cp',
        'jc_d1', 'jc_d2', 'jc_d3', 'jc_d4', 'jc_d5',
        'mg_gamma0', 'mg_c0', 'mg_s',
        'sg_Y0', 'sg_Ymax', 'sg_beta', 'sg_n', 'sg_bp', 'sg_bT',
        'yeoh_c10', 'yeoh_c20', 'yeoh_c30', 'mr_c10', 'mr_c01', 'k_bulk',
        'cdp_f_t0', 'cdp_f_c0', 'cdp_g_f', 'cdp_l_ch',
        'hill_F', 'hill_G', 'hill_H', 'hill_L', 'hill_M', 'hill_N', 'hill_sigma_y0',
        'foam_plateau_stress', 'foam_densification_strain', 'foam_alpha', 'foam_hardening',
        'jh2_sigma_hel', 'jh2_p_hel', 'jh2_t_max', 'jh2_A', 'jh2_N', 'jh2_B', 'jh2_M', 'jh2_C',
        'jh2_D1', 'jh2_D2', 'jh2_K1', 'jh2_K2', 'jh2_K3', 'jh2_beta',
        'dp_cohesion', 'dp_friction_angle', 'dp_dilatancy_angle', 'dp_tensile_cutoff', 'dp_hardening_modulus', 'k0_earth_pressure',
        'cap_X0', 'cap_W', 'cap_D1', 'cap_D2', 'cap_R',
        'hb_sigma_ci', 'hb_mi', 'hb_gsi', 'hb_D',
        'fc', 'ft', 'G_f', 'moisture_content', 'dif_cap_compression', 'dif_cap_tension',
        'rht_A', 'rht_N', 'rht_B', 'rht_M', 'rht_Q0', 'rht_BQ', 'rht_D1', 'rht_D2',
        'rht_p_crush', 'rht_p_lock', 'rht_alpha0', 'rht_n_comp', 'rht_betac', 'rht_deltat', 'rht_f_el_c',
        'kc_auto_generate', 'kc_a0', 'kc_a1', 'kc_a2', 'kc_a0y', 'kc_a1y', 'kc_a2y', 'kc_a1r', 'kc_a2r', 'kc_b1', 'kc_omega',
        'cscm_alpha', 'cscm_theta', 'cscm_lambda', 'cscm_beta', 'cscm_R', 'cscm_X0', 'cscm_W', 'cscm_D1', 'cscm_D2'
    ];
    if (mpmFemKeys.includes(key)) return 'MPM+FEM';

    if (key === 'material_model' || key === 'preset') return 'ALL';

    return 'ALL';
}

export function getSolverBadgeHTML(scope: SolverScope, compact = false): string {
    let cls = 'solver-badge-all';
    let text = 'ALL';
    let title = 'Universal parameter: active across all physics engines';

    if (scope === 'MPM') {
        cls = 'solver-badge-mpm';
        text = compact ? 'MPM' : 'MPM ONLY';
        title = 'Material Point Method ONLY (Particle Continuum)';
    } else if (scope === 'SPH') {
        cls = 'solver-badge-fv';
        text = compact ? 'SPH' : 'SPH ONLY';
        title = 'Meshless Smoothed Particle Hydrodynamics ONLY (ALE-Riemann / TL-SPH)';
    } else if (scope === 'MPM+SPH') {
        cls = 'solver-badge-mpm';
        text = compact ? 'MPM·SPH' : 'MPM · SPH';
        title = 'Shared: MPM & Meshless SPH Particle Continuums';
    } else if (scope === 'FEM') {
        cls = 'solver-badge-fem';
        text = compact ? 'FEM' : 'FEM ONLY';
        title = 'Finite Element Method ONLY (Solid Elements)';
    } else if (scope === 'FV') {
        cls = 'solver-badge-fv';
        text = compact ? 'FV' : 'FV ONLY';
        title = 'Finite Volume CFD ONLY (Eulerian Fluid / Gas / JWL)';
    } else if (scope === 'MPM+FEM') {
        cls = 'solver-badge-mpm-fem';
        text = compact ? 'MPM·FEM' : 'MPM · FEM';
        title = 'Shared: MPM Particle Continuum & FEM Solid Elements';
    } else if (scope === 'MPM+FV') {
        cls = 'solver-badge-mpm-fv';
        text = compact ? 'MPM·FV' : 'MPM · FV';
        title = 'Shared: MPM Particle Reactive Burn & FV Eulerian Reactive CFD';
    } else if (scope === 'FEM+FV') {
        cls = 'solver-badge-fem-fv';
        text = compact ? 'FEM·FV' : 'FEM · FV';
        title = 'Shared: FEM Lagrangian Structures & FV Eulerian Reactive CFD';
    }

    return `<span class="solver-scope-badge ${cls}" title="${title}">${text}</span>`;
}

const SHARED_PARTICLE_PARAM_RE = /^(track_mpm_velocity|showMPMParticles|mpmParticle.*|mpm_topology|export_mpm|export_mpm_density_grid|qty_mpm_.*)$/;

export function getParameterInfo(key: string, nodeType?: string, isSphContext?: boolean): ParameterDefinition {
    const scope = getSolverScope(key, nodeType);
    const sphActive = Boolean(isSphContext) || nodeType === 'SPHDomain3D' || nodeType === 'SPHObject3D';

    if (nodeType === 'SPHDomain3D') {
        if (key === 'flux_scheme') {
            return {
                key: 'flux_scheme',
                label: 'Inter-Particle Riemann Flux / Dissipation',
                category: 'SPH Riemann & Shock Capturing',
                shortDesc: 'Pairwise Godunov-SPH Riemann flux solver or Monaghan artificial viscosity',
                detailedDesc: 'Selects inter-particle shock-capturing flux F*_ij along pairwise unit normal n_ij = (x_j - x_i)/|x_j - x_i|: Gamma-Riemann HLLC (default, multi-phase impedance-weighted HLLC contact-preserving Riemann solver handling 1000:1 gas/solid and water/air density jumps), Acoustic Riemann (linearized Dukowicz/Parshikov acoustic impedance star state p*, v*), or Monaghan AV (classic Monaghan-Gingold α/β artificial shock viscosity).',
                allowedValues: ['Gamma-Riemann HLLC', 'Acoustic Riemann', 'Monaghan AV'],
                defaultVal: 'Gamma-Riemann HLLC',
                solverScope: 'SPH'
            };
        }
        if (key === 'precision') {
            return {
                key: 'precision',
                label: 'Floating-Point Arithmetic Precision',
                category: 'Hardware & Execution',
                shortDesc: 'FP32 single precision (~188 B/particle) or FP64 double precision (~328 B/particle)',
                detailedDesc: 'Selects GPU/CPU floating-point precision for meshless SPH SoA buffers and pairwise Riemann kernels: FP32 (~188 B/particle, maximum GPU warp throughput) or FP64 (~328 B/particle, machine-precision energy/momentum conservation for extreme hydrostatic or long-duration acoustic benchmarks).',
                allowedValues: ['FP32', 'FP64'],
                defaultVal: 'FP32',
                solverScope: 'SPH'
            };
        }
        if (['bc_x_min', 'bc_x_max', 'bc_y_min', 'bc_y_max', 'bc_z_min', 'bc_z_max'].includes(key) && PARAMETER_DEFINITIONS[key]) {
            const baseBc = PARAMETER_DEFINITIONS[key];
            return {
                ...baseBc,
                category: 'SPH Domain Truncation & Walls',
                shortDesc: 'Meshless domain-plane boundary condition (Reflecting, FreeSlip, Sticky, Transmitting, LysmerDashpot, or Terminate)',
                detailedDesc: 'Enforces meshless boundary conditions at the domain bounding plane: Reflecting / FreeSlip (mirror normal velocity v_n = 0 with free tangential slip), Sticky (no-slip clamped wall v = 0), Transmitting (open far-field outflow / particle radiation), LysmerDashpot (viscous ρ·c_p / ρ·c_s absorbing half-space dashpot traction), or Terminate (halt run when shock/fragment reaches plane).',
                allowedValues: ['Reflecting', 'FreeSlip', 'Sticky', 'Transmitting', 'LysmerDashpot', 'Terminate'],
                defaultVal: 'Transmitting',
                solverScope: 'SPH'
            };
        }
    }

    if (PARAMETER_DEFINITIONS[key]) {
        const def = PARAMETER_DEFINITIONS[key];
        if (sphActive && SHARED_PARTICLE_PARAM_RE.test(key)) {
            return {
                ...def,
                label: def.label.replace(/\bMPM\b/g, 'γ-SPH').replace(/\bv_mpm\b/g, 'v_sph').replace(/\bu_mpm\b/g, 'u_sph'),
                shortDesc: def.shortDesc.replace(/\bMPM\b/g, 'γ-SPH'),
                solverScope: 'SPH'
            };
        }
        return {
            ...def,
            solverScope: (nodeType === 'SPHDomain3D' || nodeType === 'SPHObject3D') ? 'SPH' : (def.solverScope || scope)
        };
    }
    
    // Format fallback for uncatalogued or custom keys
    const formattedLabel = key
        .replace(/_/g, ' ')
        .replace(/\b\w/g, c => c.toUpperCase());

    return {
        key: key,
        label: formattedLabel,
        category: 'General Parameter',
        solverScope: scope,
        shortDesc: `Parameter ${formattedLabel} for ${nodeType || 'node'}`,
        detailedDesc: `Configuration property "${key}" controlling simulation behavior in ${nodeType || 'this node'}.`
    };
}

export function getNodeDefinition(nodeType: string): NodeDefinition {
    if (NODE_DEFINITIONS[nodeType]) {
        return NODE_DEFINITIONS[nodeType];
    }

    return {
        type: nodeType,
        title: nodeType,
        category: 'Simulation Node',
        shortDesc: `Simulation graph node (${nodeType})`,
        fullDescHtml: `
            <div class="node-doc-section">
                <div class="node-doc-heading">${nodeType}</div>
                <p>Standard computation graph node of type <strong>${nodeType}</strong> in the BlastDemon multi-physics framework.</p>
            </div>
        `
    };
}

export function getNodeDescription(nodeType: string): string {
    const def = getNodeDefinition(nodeType);
    return def.shortDesc;
}

// Active Popover Global Reference
let activePopoverEl: HTMLElement | null = null;
let activePopoverTriggerEl: HTMLElement | null = null;
let popoverTimeoutId: any = null;

export function closeActiveParameterPopover(): void {
    if (popoverTimeoutId) {
        clearTimeout(popoverTimeoutId);
        popoverTimeoutId = null;
    }
    if (activePopoverEl) {
        activePopoverEl.remove();
        activePopoverEl = null;
        activePopoverTriggerEl = null;
    }
}

export function showParameterPopover(
    targetEl: HTMLElement,
    key: string,
    nodeType?: string,
    event?: MouseEvent,
    isSphContext?: boolean
): void {
    // If popover for this same element is already open, do nothing
    if (activePopoverTriggerEl === targetEl && activePopoverEl) {
        return;
    }
    closeActiveParameterPopover();

    const info = getParameterInfo(key, nodeType, isSphContext);
    const scope = info.solverScope || getSolverScope(key, nodeType);
    const badgeHTML = getSolverBadgeHTML(scope, false);

    let scopeDesc = 'Universal parameter: evaluated across all active solvers.';
    if (scope === 'MPM') scopeDesc = 'Active strictly for Material Point Method (MPM) particle continuum dynamics.';
    else if (scope === 'SPH') scopeDesc = 'Active strictly for Meshless 3D ALE-Riemann & Total-Lagrangian SPH particle dynamics.';
    else if (scope === 'MPM+SPH') scopeDesc = 'Shared particle formulation: active for both MPM and Meshless SPH continuums.';
    else if (scope === 'FEM') scopeDesc = 'Active strictly for Finite Element Method (FEM) Lagrangian structural elements.';
    else if (scope === 'FV') scopeDesc = 'Active strictly for Finite Volume (FV) Eulerian fluid / blast gas dynamics.';
    else if (scope === 'MPM+FEM') scopeDesc = 'Shared solid mechanics formulation: active for both MPM particles and FEM hex elements.';
    else if (scope === 'MPM+FV') scopeDesc = 'Shared reactive burn formulation: active for both MPM particles and FV Eulerian explosive dynamics.';

    const popover = document.createElement('div');
    popover.className = 'param-popover';
    popover.style.position = 'fixed';
    popover.style.zIndex = '999999';

    popover.innerHTML = `
        <div class="param-popover-header">
            <div class="param-popover-title-row">
                <span class="param-popover-title">${info.label}</span>
                ${info.unit && info.unit !== 'dim' ? `<span class="param-popover-unit">${info.unit}</span>` : ''}
            </div>
            <div style="display:flex; justify-content:space-between; align-items:center; margin-top:2px;">
                ${info.category ? `<div class="param-popover-category">${info.category}</div>` : '<div></div>'}
                ${badgeHTML}
            </div>
        </div>
        <div class="param-popover-body">
            <div class="param-popover-scope-row">
                <span class="param-popover-scope-label">Solver Scope:</span>
                <span style="font-size:9.5px; color:#ddd;">${scopeDesc}</span>
            </div>
            <div class="param-popover-short">${info.shortDesc}</div>
            <div class="param-popover-details">${info.detailedDesc}</div>
        </div>
    `;

    document.body.appendChild(popover);
    activePopoverEl = popover;
    activePopoverTriggerEl = targetEl;

    // Positioning
    const targetRect = targetEl.getBoundingClientRect();
    const popRect = popover.getBoundingClientRect();
    const padding = 10;

    let left = targetRect.right + 10;
    let top = targetRect.top - 5;

    // If overflowing right of screen, position to the left of target
    if (left + popRect.width > window.innerWidth - padding) {
        left = targetRect.left - popRect.width - 10;
    }
    // If overflowing left, clamp
    if (left < padding) {
        left = padding;
    }
    // If overflowing bottom, clamp upward
    if (top + popRect.height > window.innerHeight - padding) {
        top = window.innerHeight - padding - popRect.height;
    }
    if (top < padding) {
        top = padding;
    }

    popover.style.left = `${left}px`;
    popover.style.top = `${top}px`;

    // Close listener on mouse leave
    const cleanup = () => {
        closeActiveParameterPopover();
    };

    targetEl.addEventListener('mouseleave', () => {
        popoverTimeoutId = setTimeout(cleanup, 250);
    }, { once: true });

    popover.addEventListener('mouseenter', () => {
        if (popoverTimeoutId) {
            clearTimeout(popoverTimeoutId);
            popoverTimeoutId = null;
        }
    });

    popover.addEventListener('mouseleave', () => {
        closeActiveParameterPopover();
    }, { once: true });
}

export function showNodeDetailsModal(nodeType: string, customTitle?: string): void {
    const existing = document.querySelector('.node-modal-backdrop');
    if (existing) existing.remove();

    const def = getNodeDefinition(nodeType);

    const backdrop = document.createElement('div');
    backdrop.className = 'node-modal-backdrop';

    const modal = document.createElement('div');
    modal.className = 'node-modal-dialog';

    modal.innerHTML = `
        <div class="node-modal-header">
            <div class="node-modal-title-group">
                <div class="node-modal-title">${customTitle || def.title}</div>
                <div class="node-modal-category">${def.category}</div>
            </div>
            <button class="node-modal-close" title="Close">✕</button>
        </div>
        <div class="node-modal-body">
            ${def.fullDescHtml}
        </div>
    `;

    backdrop.appendChild(modal);
    document.body.appendChild(backdrop);

    const closeBtn = modal.querySelector('.node-modal-close') as HTMLElement;
    closeBtn?.addEventListener('click', () => backdrop.remove());
    backdrop.addEventListener('click', (e) => {
        if (e.target === backdrop) backdrop.remove();
    });

    const keyListener = (e: KeyboardEvent) => {
        if (e.key === 'Escape') {
            backdrop.remove();
            document.removeEventListener('keydown', keyListener);
        }
    };
    document.addEventListener('keydown', keyListener);
}

// ============================================================================
// 4. SSOT PARAMETER KEYS, GATING & SECTION ACCORDIONS
// ============================================================================

export interface NodeSectionInfo {
    title: string;
    color: string;
    defaultCollapsed: boolean;
}

export function getParamKeysForNode(
    nodeType: string,
    parameters: Record<string, any>,
    is3D: boolean = false,
    isCoupled: boolean = false
): string[] {
    let keys: string[] = [];

    if (nodeType === 'Material') {
        const matModel = parameters['material_model'] || 'Hypoelastic';
        const isEnergetic = ['JWL Programmed Burn', 'Lee-Tarver Ignition & Growth', 'CREST Reactive Burn', 'Davis Reactive Burn'].includes(matModel);

        if (matModel === 'Ideal Gas' || matModel === 'Air') {
            keys = ['ambient_air_target', 'material_model', 'preset', 'density', 'atm_pressure', 'atm_temperature', 'initial_temperature', 'gamma', 'ideal_gamma', 'ideal_R', 'ambient_o2_fraction', 'enable_gas_splitting'];
        } else if (matModel === 'JWL Detonation Gas' || matModel === 'JWL Charge') {
            keys = [
                'charge_target', 'material_model', 'preset', 'composition', 'rho', 'density', 'detonation_energy', 'det_vel', 'initial_temperature',
                'jwl_A', 'jwl_B', 'jwl_R1', 'jwl_R2', 'jwl_omega', 'burn_zone_cells',
                'afterburn_enabled', 'afterburn_energy', 'afterburn_fuel_fraction', 'afterburn_stoich_ratio',
                'afterburn_ignition_temp', 'afterburn_tau_chem', 'afterburn_c_edc', 'afterburn_tau_expansion',
                'afterburn_ambient_o2_fraction', 'enable_gas_splitting'
            ];
        } else if (matModel === 'Ideal Gas Charge') {
            keys = ['charge_target', 'material_model', 'preset', 'composition', 'ideal_rho_0', 'density', 'ideal_e_0', 'detonation_energy', 'initial_temperature', 'ideal_gamma', 'ideal_R', 'enable_gas_splitting'];
        } else if (matModel === 'Drucker-Prager' || matModel === 'Mohr-Coulomb') {
            keys = [
                'seabed_target', 'material_model', 'preset', 'transfer_scheme',
                'density', 'youngs_modulus', 'poissons_ratio',
                'dp_friction_angle', 'dp_cohesion', 'dp_dilatancy_angle', 'dp_tensile_cutoff', 'dp_hardening_modulus', 'k0_earth_pressure',
                'failure_strain', 'tensile_failure_stress',
                'directional_crack_band', 'nonlocal_radius',
                'enable_strain_erosion', 'erosion_strain',
                'enable_stress_erosion', 'erosion_stress',
                'enable_damage_erosion', 'max_damage',
                'enable_timestep_erosion', 'timestep_erosion_factor',
                'min_volume_ratio', 'max_volume_ratio',
                'enable_heterogeneity', 'weibull_modulus', 'weibull_scale', 'weibull_ref_volume', 'weibull_corr_length', 'weibull_seed'
            ];
        } else if (matModel === 'Geological Cap (MAT_025)' || matModel === 'Geological Cap') {
            keys = [
                'seabed_target', 'material_model', 'preset', 'transfer_scheme',
                'density', 'youngs_modulus', 'poissons_ratio',
                'dp_friction_angle', 'dp_cohesion', 'dp_dilatancy_angle', 'dp_tensile_cutoff', 'dp_hardening_modulus', 'k0_earth_pressure',
                'cap_X0', 'cap_W', 'cap_D1', 'cap_D2', 'cap_R',
                'failure_strain', 'tensile_failure_stress',
                'directional_crack_band', 'nonlocal_radius',
                'enable_strain_erosion', 'erosion_strain',
                'enable_stress_erosion', 'erosion_stress',
                'enable_damage_erosion', 'max_damage',
                'enable_timestep_erosion', 'timestep_erosion_factor',
                'min_volume_ratio', 'max_volume_ratio',
                'enable_heterogeneity', 'weibull_modulus', 'weibull_scale', 'weibull_ref_volume', 'weibull_corr_length', 'weibull_seed'
            ];
        } else if (matModel === 'Hoek-Brown Rock') {
            keys = [
                'seabed_target', 'material_model', 'preset', 'transfer_scheme',
                'density', 'youngs_modulus', 'poissons_ratio',
                'hb_sigma_ci', 'hb_mi', 'hb_gsi', 'hb_D',
                'dp_dilatancy_angle', 'dp_tensile_cutoff', 'k0_earth_pressure',
                'failure_strain', 'tensile_failure_stress',
                'directional_crack_band', 'nonlocal_radius',
                'enable_strain_erosion', 'erosion_strain',
                'enable_stress_erosion', 'erosion_stress',
                'enable_damage_erosion', 'max_damage',
                'enable_timestep_erosion', 'timestep_erosion_factor',
                'min_volume_ratio', 'max_volume_ratio',
                'enable_heterogeneity', 'weibull_modulus', 'weibull_scale', 'weibull_ref_volume', 'weibull_corr_length', 'weibull_seed'
            ];
        } else if (matModel === 'Crushable Foam') {
            keys = [
                'material_model', 'preset', 'transfer_scheme',
                'density', 'youngs_modulus', 'poissons_ratio',
                'foam_plateau_stress', 'foam_densification_strain', 'foam_alpha', 'foam_hardening',
                'dp_tensile_cutoff', 'failure_strain',
                'enable_strain_erosion', 'erosion_strain',
                'enable_stress_erosion', 'erosion_stress',
                'enable_damage_erosion', 'max_damage',
                'enable_timestep_erosion', 'timestep_erosion_factor',
                'min_volume_ratio', 'max_volume_ratio',
                'enable_heterogeneity', 'weibull_modulus', 'weibull_scale', 'weibull_ref_volume', 'weibull_corr_length', 'weibull_seed'
            ];
        } else if (matModel === 'Johnson-Holmquist JH-2') {
            keys = [
                'material_model', 'preset', 'transfer_scheme',
                'density', 'youngs_modulus', 'poissons_ratio',
                'jh2_sigma_hel', 'jh2_p_hel', 'jh2_t_max',
                'jh2_A', 'jh2_N', 'jh2_B', 'jh2_M', 'jh2_C',
                'jh2_D1', 'jh2_D2', 'jh2_K1', 'jh2_K2', 'jh2_K3', 'jh2_beta',
                'failure_strain', 'tensile_failure_stress',
                'enable_strain_erosion', 'erosion_strain',
                'enable_stress_erosion', 'erosion_stress',
                'enable_damage_erosion', 'max_damage',
                'enable_timestep_erosion', 'timestep_erosion_factor',
                'min_volume_ratio', 'max_volume_ratio',
                'enable_heterogeneity', 'weibull_modulus', 'weibull_scale', 'weibull_ref_volume', 'weibull_corr_length', 'weibull_seed'
            ];
        } else if (isEnergetic) {
            keys = ['material_model', 'preset', 'transfer_scheme', 'solid_model', 'burn_model', 'product_model'];

            // Pillar 1: Solid Reactant EOS
            const solidModel = parameters['solid_model'] || (matModel.includes('CREST') || matModel.includes('Davis') ? 'Davis Solid Reactant' : 'Mie-Grüneisen Shock Reactant');
            keys.push('density', 'youngs_modulus', 'poissons_ratio', 'yield_stress', 'initial_temperature');
            if (solidModel.includes('Davis')) {
                keys.push('davis_c0', 'davis_s1', 'davis_gamma0', 'davis_cv', 'davis_t0', 'davis_rho0');
            } else if (solidModel.includes('JWL')) {
                keys.push('jwlr_A', 'jwlr_B', 'jwlr_R1', 'jwlr_R2', 'jwlr_omega', 'jwlr_Cv', 'jwlr_T0', 'mixture_rule');
            } else {
                keys.push('mg_c0', 'mg_s', 'mg_gamma0');
            }

            // Pillar 2: Reaction Kinetics
            const burnModel = parameters['burn_model'] || (matModel === 'Lee-Tarver Ignition & Growth' ? 'Lee-Tarver 3-Stage ODE' : (matModel === 'CREST Reactive Burn' ? 'CREST Shock Entropy Kinetics' : 'Programmed Wavefront Burn'));
            if (burnModel.includes('Lee-Tarver')) {
                keys.push('det_vel', 'detonation_energy', 'lt_I', 'lt_a', 'lt_b', 'lt_x', 'lt_F_ig_max', 'lt_G1', 'lt_c', 'lt_d', 'lt_y', 'lt_F_G1_max', 'lt_G2', 'lt_e', 'lt_g', 'lt_z', 'lt_F_G2_min');
            } else if (burnModel.includes('CREST')) {
                keys.push('crest_b1', 'crest_c1', 'crest_m1', 'crest_b2', 'crest_c2', 'crest_c3', 'crest_m2', 'crest_s0', 'crest_s_threshold', 'crest_awe_K0s', 'crest_awe_A1', 'crest_awe_A2', 'crest_awe_A3', 'crest_awe_B1', 'crest_awe_B2', 'crest_awe_B3', 'crest_awe_fc', 'crest_awe_delta', 'crest_awe_Gamma1', 'crest_awe_Gamma2', 'crest_awe_gamma00', 'crest_awe_m', 'crest_awe_c0', 'crest_awe_c1', 'crest_awe_c2', 'crest_awe_c3', 'crest_awe_c6', 'crest_awe_c8', 'crest_awe_c9', 'crest_awe_c10', 'crest_awe_c11', 'crest_awe_c12', 'crest_awe_c13');
            } else {
                keys.push('det_vel', 'detonation_energy', 'burn_zone_cells', 'tau_burn_min');
            }

            // Pillar 3: Detonation Products EOS
            const prodModel = parameters['product_model'] || (matModel.includes('CREST') || matModel.includes('Davis') ? 'Davis Detonation Product' : 'JWL Product Gas');
            if (prodModel.includes('Davis')) {
                keys.push('davis_a', 'davis_b', 'davis_k', 'davis_vc', 'davis_pc', 'davis_q_det');
            } else {
                keys.push('jwl_A', 'jwl_B', 'jwl_R1', 'jwl_R2', 'jwl_omega');
            }

            // Pillar 4: Aerobic Afterburn Kinetics (Universal for Pure-JWL, Lee-Tarver-JWL, and CREST-Davis)
            keys.push(
                'afterburn_enabled', 'afterburn_energy', 'afterburn_fuel_fraction', 'afterburn_stoich_ratio',
                'afterburn_ignition_temp', 'afterburn_tau_chem', 'afterburn_c_edc', 'afterburn_tau_expansion',
                'afterburn_ambient_o2_fraction',
                'enable_density_erosion', 'erosion_min_density', 'erosion_min_density_ratio', 'erode_to_fv_grid', 'enable_gas_splitting'
            );
        } else if (matModel === 'Hyperelastic (Yeoh)') {
            keys = ['material_model', 'preset', 'transfer_scheme', 'density', 'yeoh_c10', 'yeoh_c20', 'yeoh_c30', 'k_bulk'];
        } else if (matModel === 'Hyperelastic (Mooney-Rivlin)') {
            keys = ['material_model', 'preset', 'transfer_scheme', 'density', 'mr_c10', 'mr_c01', 'k_bulk'];
        } else if (matModel === 'Concrete Damage Plasticity (CDP)') {
            keys = [
                'material_model', 'preset', 'transfer_scheme', 'density', 'youngs_modulus', 'poissons_ratio', 'cdp_f_t0', 'cdp_f_c0', 'cdp_g_f', 'cdp_l_ch',
                'enable_strain_erosion', 'erosion_strain',
                'enable_stress_erosion', 'erosion_stress',
                'enable_damage_erosion', 'max_damage',
                'enable_timestep_erosion', 'timestep_erosion_factor',
                'min_volume_ratio', 'max_volume_ratio',
                'enable_heterogeneity', 'weibull_modulus', 'weibull_scale', 'weibull_ref_volume', 'weibull_corr_length', 'weibull_seed'
            ];
        } else if (matModel === 'Hill48 Orthotropic') {
            keys = [
                'material_model', 'preset', 'transfer_scheme', 'density', 'youngs_modulus', 'poissons_ratio', 'hill_F', 'hill_G', 'hill_H', 'hill_L', 'hill_M', 'hill_N', 'hill_sigma_y0',
                'enable_strain_erosion', 'erosion_strain',
                'enable_stress_erosion', 'erosion_stress',
                'enable_damage_erosion', 'max_damage',
                'enable_timestep_erosion', 'timestep_erosion_factor',
                'min_volume_ratio', 'max_volume_ratio',
                'enable_heterogeneity', 'weibull_modulus', 'weibull_scale', 'weibull_ref_volume', 'weibull_corr_length', 'weibull_seed'
            ];
        } else if (matModel === 'Tait Water') {
            keys = [
                'material_model', 'preset', 'transfer_scheme', 'density', 'initial_temperature',
                'tait_gamma', 'tait_B', 'tait_rho0', 'tait_c0',
                'tait_p_cav', 'tait_p0', 'tait_viscosity', 'tait_gruneisen', 'tait_variant', 'tait_variant_str',
                'bulk_viscosity_b1', 'bulk_viscosity_b2',
                'enable_density_erosion', 'erosion_min_density', 'erosion_min_density_ratio', 'erode_to_fv_grid', 'enable_gas_splitting'
            ];
        } else if (matModel === 'Linear Elastic') {
            keys = [
                'material_model', 'preset', 'transfer_scheme', 'density', 'youngs_modulus', 'poissons_ratio', 'tensile_failure_stress',
                'enable_strain_erosion', 'erosion_strain',
                'enable_stress_erosion', 'erosion_stress',
                'enable_damage_erosion', 'max_damage',
                'enable_timestep_erosion', 'timestep_erosion_factor',
                'min_volume_ratio', 'max_volume_ratio',
                'enable_heterogeneity', 'weibull_modulus', 'weibull_scale', 'weibull_ref_volume', 'weibull_corr_length', 'weibull_seed',
                'enable_anisotropy', 'anisotropy_ratio', 'anisotropy_axis', 'anisotropy_dir_x', 'anisotropy_dir_y', 'anisotropy_dir_z'
            ];
        } else if (matModel === 'Johnson-Cook + Mie-Grüneisen') {
            keys = [
                'material_model', 'preset', 'transfer_scheme', 'smooth_plastic_strain', 'nonlocal_radius',
                'density', 'youngs_modulus', 'poissons_ratio',
                'failure_strain', 'tensile_failure_stress',
                'jc_A', 'jc_B', 'jc_n', 'jc_C', 'jc_m', 'jc_eps0_dot',
                'jc_d1', 'jc_d2', 'jc_d3', 'jc_d4', 'jc_d5',
                'T_melt', 'T_room', 'initial_temperature', 'Cp',
                'mg_gamma0', 'mg_c0', 'mg_s',
                'enable_strain_erosion', 'erosion_strain',
                'enable_stress_erosion', 'erosion_stress',
                'enable_damage_erosion', 'max_damage',
                'enable_timestep_erosion', 'timestep_erosion_factor',
                'min_volume_ratio', 'max_volume_ratio',
                'enable_heterogeneity', 'weibull_modulus', 'weibull_scale', 'weibull_ref_volume', 'weibull_corr_length', 'weibull_seed',
                'enable_anisotropy', 'anisotropy_ratio', 'anisotropy_axis', 'anisotropy_dir_x', 'anisotropy_dir_y', 'anisotropy_dir_z'
            ];
        } else if (matModel === 'Steinberg-Guinan') {
            keys = [
                'material_model', 'preset', 'transfer_scheme', 'smooth_plastic_strain', 'nonlocal_radius',
                'density', 'youngs_modulus', 'poissons_ratio',
                'sg_Y0', 'sg_Ymax', 'sg_beta', 'sg_n', 'sg_bp', 'sg_bT',
                'T_melt', 'T_room', 'initial_temperature', 'Cp',
                'mg_gamma0', 'mg_c0', 'mg_s',
                'failure_strain', 'tensile_failure_stress',
                'enable_strain_erosion', 'erosion_strain',
                'enable_stress_erosion', 'erosion_stress',
                'enable_damage_erosion', 'max_damage',
                'enable_timestep_erosion', 'timestep_erosion_factor',
                'min_volume_ratio', 'max_volume_ratio',
                'enable_heterogeneity', 'weibull_modulus', 'weibull_scale', 'weibull_ref_volume', 'weibull_corr_length', 'weibull_seed',
                'enable_anisotropy', 'anisotropy_ratio', 'anisotropy_axis', 'anisotropy_dir_x', 'anisotropy_dir_y', 'anisotropy_dir_z'
            ];
        } else if (matModel === 'RHT Concrete') {
            keys = [
                'material_model', 'preset', 'transfer_scheme',
                'density', 'youngs_modulus', 'poissons_ratio',
                'fc', 'ft', 'G_f', 'moisture_content', 'dif_cap_compression', 'dif_cap_tension',
                'directional_crack_band', 'nonlocal_radius',
                'failure_strain', 'tensile_failure_stress',
                'rht_A', 'rht_N', 'rht_B', 'rht_M', 'rht_Q0', 'rht_BQ', 'rht_D1', 'rht_D2',
                'rht_p_crush', 'rht_p_lock', 'rht_alpha0', 'rht_n_comp', 'rht_betac', 'rht_deltat', 'rht_f_el_c',
                'enable_strain_erosion', 'erosion_strain',
                'enable_stress_erosion', 'erosion_stress',
                'enable_damage_erosion', 'max_damage',
                'enable_timestep_erosion', 'timestep_erosion_factor',
                'min_volume_ratio', 'max_volume_ratio',
                'enable_heterogeneity', 'weibull_modulus', 'weibull_scale', 'weibull_ref_volume', 'weibull_corr_length', 'weibull_seed',
                'enable_anisotropy', 'anisotropy_ratio', 'anisotropy_axis', 'anisotropy_dir_x', 'anisotropy_dir_y', 'anisotropy_dir_z'
            ];
        } else if (matModel === 'Karagozian & Case (K&C)' || matModel === 'Karagozian & Case' || matModel === 'K&C Concrete') {
            keys = [
                'material_model', 'preset', 'transfer_scheme',
                'density', 'youngs_modulus', 'poissons_ratio',
                'fc', 'ft', 'G_f', 'moisture_content', 'dif_cap_compression', 'dif_cap_tension',
                'directional_crack_band', 'nonlocal_radius',
                'failure_strain', 'tensile_failure_stress',
                'kc_auto_generate'
            ];
            if (parameters['kc_auto_generate'] === false) {
                keys.push('kc_a0', 'kc_a1', 'kc_a2', 'kc_a0y', 'kc_a1y', 'kc_a2y', 'kc_a1r', 'kc_a2r', 'kc_b1', 'kc_omega');
            }
            keys.push(
                'enable_strain_erosion', 'erosion_strain',
                'enable_stress_erosion', 'erosion_stress',
                'enable_damage_erosion', 'max_damage',
                'enable_timestep_erosion', 'timestep_erosion_factor',
                'min_volume_ratio', 'max_volume_ratio',
                'enable_heterogeneity', 'weibull_modulus', 'weibull_scale', 'weibull_ref_volume', 'weibull_corr_length', 'weibull_seed',
                'enable_anisotropy', 'anisotropy_ratio', 'anisotropy_axis', 'anisotropy_dir_x', 'anisotropy_dir_y', 'anisotropy_dir_z'
            );
        } else if (matModel === 'CSCM Concrete') {
            keys = [
                'material_model', 'preset', 'transfer_scheme',
                'density', 'youngs_modulus', 'poissons_ratio',
                'fc', 'ft', 'G_f', 'moisture_content', 'dif_cap_compression', 'dif_cap_tension',
                'directional_crack_band', 'nonlocal_radius',
                'failure_strain', 'tensile_failure_stress',
                'cscm_alpha', 'cscm_theta', 'cscm_lambda', 'cscm_beta', 'cscm_R', 'cscm_X0', 'cscm_W', 'cscm_D1', 'cscm_D2',
                'enable_strain_erosion', 'erosion_strain',
                'enable_stress_erosion', 'erosion_stress',
                'enable_damage_erosion', 'max_damage',
                'enable_timestep_erosion', 'timestep_erosion_factor',
                'min_volume_ratio', 'max_volume_ratio',
                'enable_heterogeneity', 'weibull_modulus', 'weibull_scale', 'weibull_ref_volume', 'weibull_corr_length', 'weibull_seed',
                'enable_anisotropy', 'anisotropy_ratio', 'anisotropy_axis', 'anisotropy_dir_x', 'anisotropy_dir_y', 'anisotropy_dir_z'
            ];
        } else {
            // Default Hypoelastic (+ optional Cowper-Symonds *MAT_024 strain-rate amplification)
            keys = [
                'material_model', 'preset', 'transfer_scheme',
                'density', 'youngs_modulus', 'poissons_ratio',
                'yield_stress', 'hardening_modulus', 'cs_C', 'cs_P',
                'failure_strain', 'tensile_failure_stress',
                'directional_crack_band', 'nonlocal_radius',
                'enable_strain_erosion', 'erosion_strain',
                'enable_stress_erosion', 'erosion_stress',
                'enable_damage_erosion', 'max_damage',
                'enable_timestep_erosion', 'timestep_erosion_factor',
                'min_volume_ratio', 'max_volume_ratio',
                'enable_heterogeneity', 'weibull_modulus', 'weibull_scale', 'weibull_ref_volume', 'weibull_corr_length', 'weibull_seed',
                'enable_anisotropy', 'anisotropy_ratio', 'anisotropy_axis', 'anisotropy_dir_x', 'anisotropy_dir_y', 'anisotropy_dir_z'
            ];
        }
    } else if (nodeType === 'DomainMesh') {
        keys = ['domain_radius', 'cell_size', 'left_bc', 'right_bc'];
    } else if (nodeType === 'DomainMesh2D' || nodeType === 'SparseDomainMesh2D') {
        const isAxisym = parameters['coordinate_system'] === 'Axisymmetric';
        keys = isAxisym
            ? ['coordinate_system', 'min_r', 'max_r', 'min_z', 'max_z', 'cell_size', 'nx', 'ny', 'bc_r_min', 'bc_r_max', 'bc_y_min', 'bc_y_max']
            : ['coordinate_system', 'xmin', 'xmax', 'ymin', 'ymax', 'cell_size', 'nx', 'ny', 'bc_x_min', 'bc_x_max', 'bc_y_min', 'bc_y_max'];
    } else if (nodeType === 'DomainMesh3D' || nodeType === 'SparseDomainMesh3D') {
        keys = ['xmin', 'xmax', 'ymin', 'ymax', 'zmin', 'zmax', 'cell_size', 'nx', 'ny', 'nz', 'bc_x_min', 'bc_x_max', 'bc_y_min', 'bc_y_max', 'bc_z_min', 'bc_z_max'];
        const hasLysmer = ['bc_x_min', 'bc_x_max', 'bc_y_min', 'bc_y_max', 'bc_z_min', 'bc_z_max'].some(k => parameters[k] === 'Lysmer' || parameters[k] === 'LysmerDashpot');
        if (hasLysmer) {
            keys.push('lysmer_rho', 'lysmer_cp', 'lysmer_cs', 'lysmer_normal_relaxation', 'lysmer_shear_relaxation');
        }
    } else if (nodeType === 'Charge1D') {
        keys = ['target_domain', 'material', 'charge_mass', 'charge_radius'];
    } else if (nodeType === 'Charge2D') {
        keys = ['target_domain', 'material', 'charge_mass', 'charge_shape', 'charge_r', 'charge_z', 'charge_radius', 'charge_height', 'charge_aspect_ratio'];
    } else if (nodeType === 'Charge3D') {
        keys = ['target_domain', 'material', 'charge_mass', 'charge_shape', 'ppc', 'charge_x', 'charge_y', 'charge_z', 'charge_radius', 'charge_height', 'charge_lx', 'charge_ly', 'charge_lz', 'charge_rot_x', 'charge_rot_y', 'charge_rot_z'];
    } else if (nodeType === 'DetonatorLocation' || nodeType === 'TriggerLocation') {
        keys = ['target_domain', 'detonator_r', 'detonator_z', 'detonator_radius', 'time_delay', 'track_mpm_velocity'];
    } else if (nodeType === 'DetonatorLocation3D' || nodeType === 'TriggerLocation3D') {
        keys = ['target_domain', 'detonator_x', 'detonator_y', 'detonator_z', 'detonator_radius', 'time_delay', 'track_mpm_velocity'];
    } else if (nodeType === 'CFDSolver3D') {
        keys = ['ambient_air_material', 'explosive_charge', 'device', 'precision', 'connected_detonators', 'init_mode', 'space_time_scheme', 'flux_scheme', 'cfl', 'endtime', 'plot_stride', 'refresh_rate'];
        if (parameters['init_mode'] === 'Hydrostatic_Stratified_3D') {
            keys.push('water_surface_z', 'seabed_surface_z', 'k0_earth_pressure');
        }
    } else if (nodeType === 'CFDSolver') {
        keys = ['domain_mesh', 'ambient_air_material', 'explosive_charge', 'precision', 'init_mode', 'space_time_scheme', 'flux_scheme', 'cfl', 'endtime'];
    } else if (nodeType === 'CFDSolver2D') {
        keys = ['ambient_air_material', 'explosive_charge', 'device', 'precision', 'connected_detonators', 'init_mode', 'space_time_scheme', 'flux_scheme', 'cfl', 'endtime', 'mesh_type', 'amr_max_levels', 'amr_threshold', 'amr_coarsen_ratio'];
    } else if (nodeType === 'MPMDomain3D') {
        keys = ['device', 'transfer_scheme', 'connected_detonators', 'particle_distribution', 'boundary_filling', 'ppc', 'velocity_scheme', 'flip_blend', 'space_time_scheme', 'smooth_plastic_strain', 'nonlocal_radius', 'enable_crack_splitting', 'mpm_formulation', 'contact_method', 'bardenhagen_grouping_policy', 'bardenhagen_initial_tie', 'enable_impact_welding', 'enable_frictional_heating', 'enable_thermal_conduction', 'enable_dem_contact', 'dem_contact_mode', 'dem_velocity_threshold', 'dem_friction', 'dem_restitution', 'dem_contact_scale', 'cfl', 'endtime'];
    } else if (nodeType === 'SPHDomain3D') {
        keys = [
            'device', 'precision', 'connected_detonators',
            'kernel_type', 'gradient_correction', 'flux_scheme', 'gamma_stab', 'av_alpha', 'av_beta',
            'time_integrator', 'ale_mode', 'ale_shift_coeff', 'morton_sort_interval',
            'particle_distribution', 'boundary_filling', 'ppc', 'particle_spacing', 'h_factor', 'h_min_ratio', 'h_max_ratio',
            'enable_gas_splitting', 'split_ratio', 'split_capacity_factor', 'max_split_level',
            'contact_friction', 'contact_stiffness', 'enable_impact_welding', 'enable_frictional_heating', 'enable_thermal_conduction', 'thermal_diffusivity',
            'smooth_plastic_strain', 'nonlocal_radius', 'enable_timestep_erosion', 'timestep_erosion_factor',
            'enable_hydrostatic_init', 'ambient_pressure', 'hydrostatic_surface_z', 'gravity_x', 'gravity_y', 'gravity_z',
            'bc_x_min', 'bc_x_max', 'bc_y_min', 'bc_y_max', 'bc_z_min', 'bc_z_max',
            'cfl', 'endtime'
        ];
    } else if (nodeType === 'MPMDomain2D') {
        keys = ['precision', 'transfer_scheme', 'connected_detonators', 'particle_distribution', 'boundary_filling', 'ppc', 'velocity_scheme', 'flip_blend', 'space_time_scheme', 'smooth_plastic_strain', 'nonlocal_radius', 'cfl', 'endtime'];
    } else if (nodeType === 'MPMObject2D') {
        keys = ['target_domain', 'material', 'shape_type', 'particle_distribution', 'boundary_filling', 'ppc', 'pos_x', 'pos_y', 'size_x', 'size_y', 'radius', 'vel_x', 'vel_y', 'angular_vel'];
    } else if (nodeType === 'MPMObject3D') {
        keys = ['target_domain', 'material', 'velocity_group', 'shape_type', 'particle_distribution', 'boundary_filling', 'ppc', 'voxelization_method', 'stl_file', 'origin_mode', 'scale_x', 'scale_y', 'scale_z', 'pos_x', 'pos_y', 'pos_z', 'rot_x', 'rot_y', 'rot_z', 'clip_z_min', 'clip_z_max', 'size_x', 'size_y', 'size_z', 'radius', 'inner_radius', 'height', 'vel_x', 'vel_y', 'vel_z', 'angular_vel_x', 'angular_vel_y', 'angular_vel_z'];
    } else if (nodeType === 'SPHObject3D') {
        keys = [
            'target_domain', 'material', 'velocity_group', 'ale_mode_override', 'is_rigid', 'is_fixed',
            'shape_type', 'particle_distribution', 'boundary_filling', 'ppc', 'voxelization_method',
            'stl_file', 'origin_mode', 'scale_x', 'scale_y', 'scale_z',
            'pos_x', 'pos_y', 'pos_z', 'rot_x', 'rot_y', 'rot_z', 'clip_z_min', 'clip_z_max',
            'size_x', 'size_y', 'size_z', 'radius', 'inner_radius', 'height',
            'vel_x', 'vel_y', 'vel_z', 'angular_vel_x', 'angular_vel_y', 'angular_vel_z'
        ];
    } else if (nodeType === 'MPMContactCoupler3D') {
        keys = ['target_domain', 'coupler_mode', 'coupler_group_tag'];
    } else if (nodeType === 'FEMDomain3D') {
        keys = [
            'device', 'precision', 'connected_detonators', 'cfl', 'endtime',
            'integration_scheme', 'hourglass_model', 'hourglass_coeff',
            'bulk_viscosity_b1', 'bulk_viscosity_b2',
            'merge_coincident_nodes', 'node_merge_tolerance',
            'enable_directional_crack_band', 'enable_nonlocal_damage',
            'debris_velocity_smoothing', 'debris_clumping', 'debris_max_clump_size', 'random_seed',
            'rebar_formulation', 'convert_failed_elements_to_mpm', 'mpm_particles_per_failed_element',
            'contact_search_method', 'pinball_radius_scale', 'erode_to_pinballs', 'crack_open_erosion_ratio',
            'contact_penalty_scale', 'contact_damping', 'friction_static', 'friction_kinetic',
            'voxel_size', 'bc_x_min', 'bc_x_max', 'bc_y_min', 'bc_y_max', 'bc_z_min', 'bc_z_max'
        ];
    } else if (nodeType === 'FEMObject3D') {
        keys = [
            'material', 'element_topology', 'shape_type', 'origin_mode', 'boundary_condition',
            'pos_x', 'pos_y', 'pos_z', 'size_x', 'size_y', 'size_z',
            'radius', 'inner_radius', 'height', 'nx', 'ny', 'nz', 'voxel_size',
            'stl_file', 'k_file', 'scale_x', 'scale_y', 'scale_z', 'rot_x', 'rot_y', 'rot_z',
            'vel_x', 'vel_y', 'vel_z', 'angular_vel_x', 'angular_vel_y', 'angular_vel_z',
            'erosion_source',
            'enable_strain_erosion', 'erosion_strain',
            'enable_stress_erosion', 'erosion_stress',
            'enable_damage_erosion', 'max_damage',
            'enable_timestep_erosion', 'timestep_erosion_factor',
            'min_volume_ratio', 'max_volume_ratio',
            'enable_cohesive_splitting', 'cohesive_fracture_energy'
        ];
    } else if (nodeType === 'FEMBeam3D' || nodeType === 'FEMRebar3D') {
        keys = [
            'target_domain', 'material',
            'node1_x', 'node1_y', 'node1_z', 'node2_x', 'node2_y', 'node2_z',
            'radius', 'diameter', 'cross_section_area', 'failure_strain'
        ];
    } else if (nodeType === 'FEMFSICoupler3D') {
        keys = ['cfl', 'endtime', 'coupling_scheme', 'pressure_integration', 'uncovering_method', 'erosion_venting', 'vacuum_density', 'vacuum_pressure'];
    } else if (nodeType === 'MarineHarbourDomain') {
        keys = [
            'device', 'precision', 'cfl', 'endtime', 'flux_scheme', 'space_time_scheme', 'init_mode',
            'water_surface_z', 'seabed_surface_z', 'gravity_z', 'k0_earth_pressure',
            'ambient_air_material', 'seawater_material',
            'water_discretization_mode',
            'nearfield_sleeve_radius', 'nearfield_ppc', 'vertical_sleeve_breach', 'weber_breakup_threshold', 'show_water_sleeve',
            'seabed_mesh_type', 'seabed_foundation', 'crater_bed_width', 'crater_bed_depth', 'undex_coupling_method', 'show_soil_mpm',
            'explosive_charge', 'connected_detonators'
        ];
    } else if (nodeType === 'FSICoupler2D' || nodeType === 'FSICoupler3D') {
        keys = ['cfl', 'endtime'];
    } else if (nodeType === 'VTKOutput') {
        keys = [
            'trigger_type', 'step_interval', 'time_interval', 'vtk_format', 'compression_level', 'float_precision', 'mpm_topology', 'custom_filename', 'vtk_dir',
            'export_cfd_2d', 'export_slices', 'export_volumes', 'export_obstacles', 'export_stl_faces', 'stl_outside_domain', 'tessellate_stl_faces', 'tessellation_max_edge', 'export_fem', 'export_mpm', 'export_mpm_density_grid', 'export_pvd',
            'qty_pressure', 'qty_density', 'qty_velocity', 'qty_energy', 'qty_reacted', 'qty_unreacted', 'qty_air', 'qty_materials', 'qty_water', 'qty_soil', 'qty_overpressure', 'qty_impulse',
            'qty_fem_stress', 'qty_fem_strain', 'qty_fem_pressure', 'qty_fem_temp', 'qty_fem_damage', 'qty_fem_vel', 'qty_fem_disp',
            'qty_mpm_stress', 'qty_mpm_strain', 'qty_mpm_damage', 'qty_mpm_pressure', 'qty_mpm_material_id', 'qty_mpm_object_id', 'qty_mpm_particle_density', 'qty_mpm_failed', 'qty_mpm_melted', 'qty_mpm_jacobian', 'qty_mpm_temp', 'qty_mpm_vel',
            'roi_enabled', 'roi_xmin', 'roi_xmax', 'roi_ymin', 'roi_ymax', 'roi_zmin', 'roi_zmax', 'volume_stride', 'slice_stride'
        ];
    } else if (nodeType === 'Telemetry3DViewport') {
        keys = [
            'viewport_refresh_rate', 'colormap', 'opacity', 'representation_mode', 'auto_range', 'show_color_bar',
            'show_gauges', 'show_stl', 'show_grid',
            'showMPMParticles', 'mpmParticleDiameter', 'mpmParticleSize', 'mpmParticleQuantity', 'mpmParticleColormap', 'mpmParticleOpacity', 'mpmParticleAutoScale', 'mpmParticleLogScale', 'mpmParticleMinVal', 'mpmParticleMaxVal',
            'showFEMMesh', 'femSolid', 'femWireframe', 'femQuantity', 'femColormap', 'femOpacity',
            'showRebar', 'showBeams'
        ];
        for (const k of Object.keys(parameters)) {
            if (!keys.includes(k) && k !== 'spatial_order' && k !== 'temporal_order' && k !== 'gauges' && k !== 'slices' && k !== 'primitives') {
                keys.push(k);
            }
        }
    } else if (nodeType === 'STLGeometry') {
        keys = ['stl_file', 'voxelization_method', 'origin_mode', 'scale_x', 'scale_y', 'scale_z', 'pos_x', 'pos_y', 'pos_z', 'rot_x', 'rot_y', 'rot_z'];
    } else if (nodeType === 'LSDynaImporter3D') {
        keys = ['k_file', 'scale_factor', 'pos_x', 'pos_y', 'pos_z', 'rot_x', 'rot_y', 'rot_z'];
    } else if (nodeType === 'RemapNode' || nodeType === 'Remap1DTo2DNode') {
        keys = ['source_model_id', 'target_solver', 'explosive_r', 'explosive_z', 'remap_radius'];
    } else if (nodeType === 'Remap1DTo3DNode' || nodeType === 'Remap2DTo3DNode' || nodeType === 'Remap3DTo3DNode') {
        keys = ['source_model_id', 'target_solver', 'explosive_x', 'explosive_y', 'explosive_z', 'remap_radius'];
    } else if (nodeType === 'VirtualGauges') {
        keys = [
            'enable_gauges', 'sampling_stride_steps',
            'export_ascii', 'export_binary', 'export_hdf5',
            'ascii_delimiter', 'ascii_precision', 'include_header',
            'output_dir', 'custom_filename',
            'qty_pressure', 'qty_overpressure', 'qty_impulse',
            'qty_density', 'qty_velocity', 'qty_energy',
            'qty_reacted', 'qty_unreacted', 'qty_air'
        ];
    } else if (nodeType === 'TelemetryText') {
        keys = [
            'stream_layout', 'filter_level', 'timestamp_mode',
            'show_timing_breakdown', 'show_memory', 'show_wallclock', 'show_dt',
            'font_size', 'buffer_capacity'
        ];
    } else {
        keys = Object.keys(parameters).filter(k => k !== 'spatial_order' && k !== 'temporal_order' && k !== 'gauges' && k !== 'slices' && k !== 'primitives');
    }

    if (isCoupled && (nodeType === 'CFDSolver' || nodeType === 'CFDSolver2D' || nodeType === 'CFDSolver3D' || nodeType === 'MPMDomain2D' || nodeType === 'MPMDomain3D' || nodeType === 'SPHDomain3D' || nodeType === 'FEMDomain3D')) {
        keys = keys.filter(k => k !== 'cfl' && k !== 'endtime');
    }

    return keys;
}

export interface ModelContext {
    hasFEM: boolean;
    hasMPM: boolean;
    hasCFD: boolean;
    hasFSI: boolean;
    hasWater: boolean;
    hasSoil: boolean;
    hasObstacles: boolean;
    hasEnergetic: boolean;
    hasRebar: boolean;
    hasBeams: boolean;
    hasGauges: boolean;
    hasMPMGrid?: boolean;
    hasSPH?: boolean;
    hasDomainMesh3D?: boolean;
    is3D: boolean;
    isCoupled: boolean;
}

export function resolveModelContext(
    context?: any,
    fallbackIs3D: boolean = true,
    fallbackIsCoupled: boolean = false
): ModelContext {
    if (context && typeof context.hasFEM === 'boolean') {
        return context as ModelContext;
    }
    const nodes: any[] = Array.isArray(context?.nodes) ? context.nodes : [];
    if (nodes.length === 0) {
        return {
            hasFEM: true,
            hasMPM: true,
            hasMPMGrid: true,
            hasSPH: true,
            hasDomainMesh3D: false,
            hasCFD: true,
            hasFSI: fallbackIsCoupled,
            hasWater: true,
            hasSoil: true,
            hasObstacles: true,
            hasEnergetic: true,
            hasRebar: true,
            hasBeams: true,
            hasGauges: true,
            is3D: fallbackIs3D,
            isCoupled: fallbackIsCoupled
        };
    }

    const hasFEM = nodes.some(n => 
        n.type === 'FEMDomain3D' || n.type === 'FEMObject3D' || n.type === 'LSDynaImporter3D' || 
        n.type === 'FEMBeam3D' || n.type === 'FEMRebar3D' || n.type === 'FEMFSICoupler3D' ||
        (n.type === 'MarineHarbourDomain' && !['Pure_FV', 'Full_Domain_MPM', 'Local_Crater_MPM'].includes(n.parameters?.seabed_mesh_type)) ||
        Boolean(n.parameters?.fem_setup)
    );

    const hasMPMGrid = nodes.some(n => 
        n.type === 'MPMDomain2D' || n.type === 'MPMDomain3D' || n.type === 'MPMObject2D' ||
        (n.type === 'MPMObject3D' && !nodes.some(d => d.type === 'SPHDomain3D')) ||
        n.type === 'FSICoupler2D' || n.type === 'FSICoupler3D' ||
        (n.type === 'FEMDomain3D' && Boolean(n.parameters?.convert_failed_elements_to_mpm)) ||
        (n.type === 'MarineHarbourDomain' && (n.parameters?.water_discretization_mode !== 'Pure_FV' || ['Hybrid_MPM_Crater_FEM_FarField', 'Full_Domain_MPM', 'Local_Crater_MPM'].includes(n.parameters?.seabed_mesh_type)))
    ) || nodes.some(n => n.type === 'MPMDomain2D' || n.type === 'MPMDomain3D');

    const hasSPH = nodes.some(n => n.type === 'SPHDomain3D' || n.type === 'SPHObject3D');
    const hasDomainMesh3D = nodes.some(n => n.type === 'DomainMesh3D' || n.type === 'SparseDomainMesh3D');

    const hasMPM = hasMPMGrid || hasSPH;

    const hasCFD = nodes.some(n => 
        n.type === 'CFDSolver' || n.type === 'CFDSolver2D' || n.type === 'CFDSolver3D' || n.type === 'ThePainter' || n.type === 'MarineHarbourDomain'
    );

    const hasFSI = nodes.some(n => 
        n.type === 'FSICoupler2D' || n.type === 'FSICoupler3D' || n.type === 'FEMFSICoupler3D' || n.type === 'MarineHarbourDomain'
    );

    const hasWater = nodes.some(n => 
        n.type === 'MarineHarbourDomain' || 
        (n.type === 'Material' && (n.parameters?.material_model === 'Tait Water' || (typeof n.parameters?.preset === 'string' && n.parameters.preset.toLowerCase().includes('water'))))
    );

    const hasSoil = nodes.some(n => 
        n.type === 'MarineHarbourDomain' || 
        (n.type === 'Material' && (n.parameters?.material_model === 'Drucker-Prager' || n.parameters?.material_model === 'Mohr-Coulomb' || (typeof n.parameters?.preset === 'string' && (n.parameters.preset.toLowerCase().includes('soil') || n.parameters.preset.toLowerCase().includes('sand') || n.parameters.preset.toLowerCase().includes('sediment')))))
    );

    const hasObstacles = nodes.some(n => 
        n.type === 'STLGeometry' || n.type === 'PrimitiveGeometry3D' || n.type === 'Obstacle3D' || n.type === 'Obstacle'
    );

    const hasEnergetic = nodes.some(n => 
        n.type === 'Charge1D' || n.type === 'Charge2D' || n.type === 'Charge3D' || 
        (n.type === 'Material' && ['JWL Programmed Burn', 'Lee-Tarver Ignition & Growth', 'CREST Reactive Burn', 'Davis Reactive Burn', 'JWL Detonation Gas', 'Ideal Gas Charge'].includes(n.parameters?.material_model))
    );

    const hasRebar = nodes.some(n => 
        n.type === 'FEMRebar3D' || (n.type === 'FEMObject3D' && n.parameters?.rebar_enabled)
    );

    const hasBeams = nodes.some(n => 
        n.type === 'FEMBeam3D'
    );

    const hasGauges = nodes.some(n => 
        n.type === 'VirtualGauges'
    );

    const is3D = nodes.some(n => 
        n.type === 'DomainMesh3D' || n.type === 'SparseDomainMesh3D' || n.type === 'CFDSolver3D' || n.type === 'MPMDomain3D' || n.type === 'SPHDomain3D' || n.type === 'SPHObject3D' || n.type === 'FEMDomain3D' || 
        n.type === 'MarineHarbourDomain' || n.type === 'FSICoupler3D' || n.type === 'FEMFSICoupler3D' || n.type === 'Telemetry3DViewport'
    ) || Boolean(fallbackIs3D);

    const isCoupled = nodes.some(n => 
        n.type === 'FSICoupler2D' || n.type === 'FSICoupler3D' || n.type === 'FEMFSICoupler3D'
    ) || Boolean(fallbackIsCoupled);

    return {
        hasFEM,
        hasMPM,
        hasMPMGrid,
        hasSPH,
        hasDomainMesh3D,
        hasCFD,
        hasFSI,
        hasWater,
        hasSoil,
        hasObstacles,
        hasEnergetic,
        hasRebar,
        hasBeams,
        hasGauges,
        is3D,
        isCoupled
    };
}

export function shouldSkipNodeParameter(
    key: string,
    nodeType: string,
    parameters: Record<string, any>,
    is3D: boolean = false,
    context?: any
): boolean {
    if (key === 'gauges' || key === 'slices' || key === 'primitives' || key === 'nr' || key === 'n_cells' || key === 'nz') {
        if (nodeType !== 'DomainMesh3D' && nodeType !== 'SparseDomainMesh3D' && nodeType !== 'FEMObject3D') {
            return true;
        }
    }
    if (nodeType === 'VirtualGauges' && key === 'telemetry_channel') return true;

    const ctx = resolveModelContext(context, is3D);

    // MarineHarbourDomain: eliminate duplicate water_material and dynamically filter according to discretization & coupling
    if (nodeType === 'MarineHarbourDomain') {
        if (key === 'water_material') return true; // duplicate of seawater_material
        const waterMode = parameters['water_discretization_mode'] || 'Spherical_MPM_Sleeve';
        if (waterMode === 'Pure_FV') {
            if (['nearfield_sleeve_radius', 'nearfield_ppc', 'vertical_sleeve_breach', 'weber_breakup_threshold', 'show_water_sleeve'].includes(key)) {
                return true;
            }
        }
        const bedType = parameters['seabed_mesh_type'] || 'Hybrid_MPM_Crater_FEM_FarField';
        if (bedType === 'Pure_FV' || bedType === 'Pure_Hex8_FEM') {
            if (['crater_bed_width', 'crater_bed_depth', 'show_soil_mpm'].includes(key)) {
                return true;
            }
        }
        if (parameters['init_mode'] !== 'Hydrostatic_Stratified_3D') {
            if (['water_surface_z', 'seabed_surface_z', 'gravity_z', 'k0_earth_pressure'].includes(key)) {
                return true;
            }
        }
    }

    if (nodeType === 'Material') {
        if (key === 'base_preset') return true;
        if (key === 'material_heterogeneity' && (!ctx.hasFEM || !parameters['enable_heterogeneity'] || Number(parameters['weibull_modulus'] ?? 10) > 0.01)) return true;
        if (!ctx.hasMPMGrid && (key === 'transfer_scheme' || key === 'mpm_formulation' || key === 'enable_crack_splitting')) return true;
        if (!ctx.hasFEM && !ctx.hasMPM && [
            'enable_strain_erosion', 'erosion_strain', 'enable_stress_erosion', 'erosion_stress',
            'enable_damage_erosion', 'max_damage', 'enable_timestep_erosion', 'timestep_erosion_factor',
            'min_volume_ratio', 'max_volume_ratio', 'enable_heterogeneity', 'weibull_modulus',
            'weibull_scale', 'weibull_ref_volume', 'weibull_corr_length', 'weibull_seed',
            'enable_anisotropy', 'anisotropy_ratio', 'anisotropy_axis',
            'anisotropy_dir_x', 'anisotropy_dir_y', 'anisotropy_dir_z', 'directional_crack_band', 'nonlocal_radius'
        ].includes(key)) return true;

        const matModel = parameters['material_model'] || 'Hypoelastic';
        const isEnergetic = ['JWL Programmed Burn', 'Lee-Tarver Ignition & Growth', 'CREST Reactive Burn', 'Davis Reactive Burn'].includes(matModel);

        if (matModel === 'Ideal Gas' || matModel === 'Air') {
            if (['density', 'atm_pressure', 'atm_temperature', 'initial_temperature', 'gamma', 'ideal_R', 'ambient_o2_fraction', 'ambient_air_target', 'material_model', 'preset'].includes(key)) {
                return false;
            }
            return true;
        }

        if (matModel === 'Tait Water') {
            if (!ctx.hasMPMGrid && (key === 'bulk_viscosity_b1' || key === 'bulk_viscosity_b2')) return true;
            if ((key === 'erosion_min_density' || key === 'erosion_min_density_ratio' || key === 'erode_to_fv_grid') && !parameters['enable_density_erosion']) return true;
            if (['material_model', 'preset', 'transfer_scheme', 'density', 'initial_temperature', 'tait_gamma', 'tait_B', 'tait_rho0', 'tait_c0', 'tait_p_cav', 'tait_p0', 'tait_viscosity', 'tait_gruneisen', 'tait_variant_str', 'bulk_viscosity_b1', 'bulk_viscosity_b2', 'enable_density_erosion', 'erosion_min_density', 'erosion_min_density_ratio', 'erode_to_fv_grid'].includes(key)) {
                return false;
            }
            return true;
        }

        if (matModel === 'Linear Elastic') {
            if (![
                'material_model', 'preset', 'transfer_scheme', 'mpm_formulation', 'density', 'youngs_modulus', 'poissons_ratio', 'tensile_failure_stress',
                'enable_strain_erosion', 'erosion_strain', 'enable_stress_erosion', 'erosion_stress',
                'enable_damage_erosion', 'max_damage', 'enable_timestep_erosion', 'timestep_erosion_factor',
                'min_volume_ratio', 'max_volume_ratio',
                'enable_heterogeneity', 'weibull_modulus', 'weibull_scale', 'weibull_ref_volume', 'weibull_corr_length', 'weibull_seed',
                'enable_anisotropy', 'anisotropy_ratio', 'anisotropy_axis', 'anisotropy_dir_x', 'anisotropy_dir_y', 'anisotropy_dir_z'
            ].includes(key)) {
                return true;
            }
        }

        if (matModel === 'JWL Detonation Gas' || matModel === 'JWL Charge') {
            const jwlAllowed = [
                'charge_target', 'material_model', 'preset', 'composition', 'density', 'detonation_energy', 'det_vel', 'initial_temperature',
                'jwl_A', 'jwl_B', 'jwl_R1', 'jwl_R2', 'jwl_omega', 'burn_zone_cells',
                'afterburn_enabled', 'afterburn_energy', 'afterburn_fuel_fraction', 'afterburn_stoich_ratio',
                'afterburn_ignition_temp', 'afterburn_tau_chem', 'afterburn_c_edc', 'afterburn_tau_expansion',
                'afterburn_ambient_o2_fraction'
            ];
            if (!jwlAllowed.includes(key)) return true;
            if (['afterburn_energy', 'afterburn_fuel_fraction', 'afterburn_stoich_ratio', 'afterburn_ignition_temp', 'afterburn_tau_chem', 'afterburn_c_edc', 'afterburn_tau_expansion', 'afterburn_ambient_o2_fraction'].includes(key) && !parameters['afterburn_enabled']) return true;
            return false;
        }

        if (matModel === 'Ideal Gas Charge') {
            const idealGasChargeAllowed = [
                'charge_target', 'material_model', 'preset', 'composition', 'density', 'detonation_energy', 'initial_temperature', 'ideal_gamma', 'ideal_R'
            ];
            return !idealGasChargeAllowed.includes(key);
        }

        if (matModel === 'Drucker-Prager' || matModel === 'Mohr-Coulomb' || matModel === 'Geological Cap (MAT_025)' || matModel === 'Geological Cap' || matModel === 'Hoek-Brown Rock') {
            const dpAllowed = [
                'seabed_target', 'material_model', 'preset', 'transfer_scheme',
                'density', 'youngs_modulus', 'poissons_ratio',
                'k0_earth_pressure',
                'failure_strain', 'tensile_failure_stress',
                'directional_crack_band', 'nonlocal_radius',
                'enable_strain_erosion', 'erosion_strain',
                'enable_stress_erosion', 'erosion_stress',
                'enable_damage_erosion', 'max_damage',
                'enable_timestep_erosion', 'timestep_erosion_factor',
                'min_volume_ratio', 'max_volume_ratio',
                'enable_density_erosion', 'erosion_min_density', 'erosion_min_density_ratio',
                'enable_heterogeneity', 'weibull_modulus', 'weibull_scale', 'weibull_ref_volume', 'weibull_corr_length', 'weibull_seed'
            ];
            if (matModel === 'Hoek-Brown Rock') {
                dpAllowed.push('hb_sigma_ci', 'hb_mi', 'hb_gsi', 'hb_D', 'dp_dilatancy_angle', 'dp_tensile_cutoff');
            } else {
                dpAllowed.push('dp_friction_angle', 'dp_cohesion', 'dp_dilatancy_angle', 'dp_tensile_cutoff', 'dp_hardening_modulus');
                if (matModel === 'Geological Cap (MAT_025)' || matModel === 'Geological Cap') {
                    dpAllowed.push('cap_X0', 'cap_W', 'cap_D1', 'cap_D2', 'cap_R');
                }
            }
            if (!dpAllowed.includes(key)) return true;
            if (key === 'erosion_strain' && !parameters['enable_strain_erosion']) return true;
            if (key === 'erosion_stress' && !parameters['enable_stress_erosion']) return true;
            if (key === 'max_damage' && !parameters['enable_damage_erosion']) return true;
            if (key === 'timestep_erosion_factor' && !parameters['enable_timestep_erosion']) return true;
            if ((key === 'erosion_min_density' || key === 'erosion_min_density_ratio') && !parameters['enable_density_erosion']) return true;
            if (key === 'nonlocal_radius' && !parameters['directional_crack_band'] && parameters['smooth_plastic_strain'] === 'Disabled') return true;
            if (['weibull_modulus', 'weibull_scale', 'weibull_ref_volume', 'weibull_corr_length', 'weibull_seed'].includes(key) && !parameters['enable_heterogeneity']) return true;
            return false;
        }

        if (matModel === 'Crushable Foam') {
            const foamAllowed = [
                'material_model', 'preset', 'transfer_scheme',
                'density', 'youngs_modulus', 'poissons_ratio',
                'foam_plateau_stress', 'foam_densification_strain', 'foam_alpha', 'foam_hardening',
                'dp_tensile_cutoff', 'failure_strain',
                'enable_strain_erosion', 'erosion_strain',
                'enable_stress_erosion', 'erosion_stress',
                'enable_damage_erosion', 'max_damage',
                'enable_timestep_erosion', 'timestep_erosion_factor',
                'min_volume_ratio', 'max_volume_ratio',
                'enable_density_erosion', 'erosion_min_density', 'erosion_min_density_ratio',
                'enable_heterogeneity', 'weibull_modulus', 'weibull_scale', 'weibull_ref_volume', 'weibull_corr_length', 'weibull_seed'
            ];
            if (!foamAllowed.includes(key)) return true;
            if (key === 'erosion_strain' && !parameters['enable_strain_erosion']) return true;
            if (key === 'erosion_stress' && !parameters['enable_stress_erosion']) return true;
            if (key === 'max_damage' && !parameters['enable_damage_erosion']) return true;
            if (key === 'timestep_erosion_factor' && !parameters['enable_timestep_erosion']) return true;
            if ((key === 'erosion_min_density' || key === 'erosion_min_density_ratio') && !parameters['enable_density_erosion']) return true;
            if (['weibull_modulus', 'weibull_scale', 'weibull_ref_volume', 'weibull_corr_length', 'weibull_seed'].includes(key) && !parameters['enable_heterogeneity']) return true;
            return false;
        }

        if (matModel === 'Johnson-Holmquist JH-2') {
            const jh2Allowed = [
                'material_model', 'preset', 'transfer_scheme',
                'density', 'youngs_modulus', 'poissons_ratio',
                'jh2_sigma_hel', 'jh2_p_hel', 'jh2_t_max',
                'jh2_A', 'jh2_N', 'jh2_B', 'jh2_M', 'jh2_C',
                'jh2_D1', 'jh2_D2', 'jh2_K1', 'jh2_K2', 'jh2_K3', 'jh2_beta',
                'failure_strain', 'tensile_failure_stress',
                'enable_strain_erosion', 'erosion_strain',
                'enable_stress_erosion', 'erosion_stress',
                'enable_damage_erosion', 'max_damage',
                'enable_timestep_erosion', 'timestep_erosion_factor',
                'min_volume_ratio', 'max_volume_ratio',
                'enable_heterogeneity', 'weibull_modulus', 'weibull_scale', 'weibull_ref_volume', 'weibull_corr_length', 'weibull_seed'
            ];
            if (!jh2Allowed.includes(key)) return true;
            if (key === 'erosion_strain' && !parameters['enable_strain_erosion']) return true;
            if (key === 'erosion_stress' && !parameters['enable_stress_erosion']) return true;
            if (key === 'max_damage' && !parameters['enable_damage_erosion']) return true;
            if (key === 'timestep_erosion_factor' && !parameters['enable_timestep_erosion']) return true;
            if (['weibull_modulus', 'weibull_scale', 'weibull_ref_volume', 'weibull_corr_length', 'weibull_seed'].includes(key) && !parameters['enable_heterogeneity']) return true;
            return false;
        }

        if (matModel === 'Steinberg-Guinan') {
            const sgAllowed = [
                'material_model', 'preset', 'transfer_scheme', 'smooth_plastic_strain', 'nonlocal_radius',
                'density', 'youngs_modulus', 'poissons_ratio',
                'sg_Y0', 'sg_Ymax', 'sg_beta', 'sg_n', 'sg_bp', 'sg_bT',
                'T_melt', 'T_room', 'initial_temperature', 'Cp',
                'mg_gamma0', 'mg_c0', 'mg_s',
                'failure_strain', 'tensile_failure_stress',
                'enable_strain_erosion', 'erosion_strain',
                'enable_stress_erosion', 'erosion_stress',
                'enable_damage_erosion', 'max_damage',
                'enable_timestep_erosion', 'timestep_erosion_factor',
                'min_volume_ratio', 'max_volume_ratio',
                'enable_heterogeneity', 'weibull_modulus', 'weibull_scale', 'weibull_ref_volume', 'weibull_corr_length', 'weibull_seed',
                'enable_anisotropy', 'anisotropy_ratio', 'anisotropy_axis', 'anisotropy_dir_x', 'anisotropy_dir_y', 'anisotropy_dir_z'
            ];
            if (!sgAllowed.includes(key)) return true;
            if (key === 'erosion_strain' && !parameters['enable_strain_erosion']) return true;
            if (key === 'erosion_stress' && !parameters['enable_stress_erosion']) return true;
            if (key === 'max_damage' && !parameters['enable_damage_erosion']) return true;
            if (key === 'timestep_erosion_factor' && !parameters['enable_timestep_erosion']) return true;
            if (key === 'nonlocal_radius' && !parameters['directional_crack_band'] && parameters['smooth_plastic_strain'] === 'Disabled') return true;
            if (['weibull_modulus', 'weibull_scale', 'weibull_ref_volume', 'weibull_corr_length', 'weibull_seed'].includes(key) && !parameters['enable_heterogeneity']) return true;
            if ((key === 'anisotropy_ratio' || key === 'anisotropy_axis' || key === 'anisotropy_dir_x' || key === 'anisotropy_dir_y' || key === 'anisotropy_dir_z') && !parameters['enable_anisotropy']) return true;
            if ((key === 'anisotropy_dir_x' || key === 'anisotropy_dir_y' || key === 'anisotropy_dir_z') && parameters['anisotropy_axis'] !== 'Custom') return true;
            return false;
        }

        if (isEnergetic) {
            const solidModel = parameters['solid_model'] || (matModel.includes('CREST') || matModel.includes('Davis') ? 'Davis Solid Reactant' : 'Mie-Grüneisen Shock Reactant');
            const burnModel = parameters['burn_model'] || (matModel === 'Lee-Tarver Ignition & Growth' ? 'Lee-Tarver 3-Stage ODE' : (matModel === 'CREST Reactive Burn' ? 'CREST Shock Entropy Kinetics' : 'Programmed Wavefront Burn'));
            const prodModel = parameters['product_model'] || (matModel.includes('CREST') || matModel.includes('Davis') ? 'Davis Detonation Product' : 'JWL Product Gas');

            // Skip non-active pillar parameters
            if (['davis_c0', 'davis_s1', 'davis_gamma0', 'davis_cv', 'davis_t0', 'davis_rho0'].includes(key) && !solidModel.includes('Davis')) return true;
            if (['mg_c0', 'mg_s', 'mg_gamma0'].includes(key) && (solidModel.includes('Davis') || solidModel.includes('JWL'))) return true;
            if (['jwlr_A', 'jwlr_B', 'jwlr_R1', 'jwlr_R2', 'jwlr_omega', 'jwlr_Cv', 'jwlr_T0', 'mixture_rule'].includes(key) && !solidModel.includes('JWL')) return true;
            if (key === 'mixture_rule' && !burnModel.includes('Lee-Tarver')) return true;

            if (['lt_I', 'lt_a', 'lt_b', 'lt_x', 'lt_F_ig_max', 'lt_G1', 'lt_c', 'lt_d', 'lt_y', 'lt_F_G1_max', 'lt_G2', 'lt_e', 'lt_g', 'lt_z', 'lt_F_G2_min'].includes(key) && !burnModel.includes('Lee-Tarver')) return true;
            if (['crest_b1', 'crest_c1', 'crest_m1', 'crest_b2', 'crest_c2', 'crest_c3', 'crest_m2', 'crest_s0', 'crest_s_threshold', 'crest_awe_K0s', 'crest_awe_A1', 'crest_awe_A2', 'crest_awe_A3', 'crest_awe_B1', 'crest_awe_B2', 'crest_awe_B3', 'crest_awe_fc', 'crest_awe_delta', 'crest_awe_Gamma1', 'crest_awe_Gamma2', 'crest_awe_gamma00', 'crest_awe_m', 'crest_awe_c0', 'crest_awe_c1', 'crest_awe_c2', 'crest_awe_c3', 'crest_awe_c6', 'crest_awe_c8', 'crest_awe_c9', 'crest_awe_c10', 'crest_awe_c11', 'crest_awe_c12', 'crest_awe_c13'].includes(key) && !burnModel.includes('CREST')) return true;
            if (['burn_zone_cells', 'tau_burn_min'].includes(key) && (burnModel.includes('Lee-Tarver') || burnModel.includes('CREST'))) return true;

            if (['davis_a', 'davis_b', 'davis_k', 'davis_vc', 'davis_pc', 'davis_q_det'].includes(key) && !prodModel.includes('Davis')) return true;
            if (['jwl_A', 'jwl_B', 'jwl_R1', 'jwl_R2', 'jwl_omega'].includes(key) && prodModel.includes('Davis')) return true;

            // Energetic models do not expose strain hardening / failure / solid strain erosion / heterogeneity / anisotropy
            if (['hardening_modulus', 'failure_strain', 'tensile_failure_stress', 'directional_crack_band', 'nonlocal_radius', 'cs_C', 'cs_P'].includes(key)) return true;
            if (['fc', 'ft', 'G_f', 'moisture_content', 'dif_cap_compression', 'dif_cap_tension'].includes(key)) return true;
            if (['jc_A', 'jc_B', 'jc_n', 'jc_C', 'jc_m', 'jc_eps0_dot', 'jc_d1', 'jc_d2', 'jc_d3', 'jc_d4', 'jc_d5', 'T_melt', 'T_room', 'Cp'].includes(key)) return true;
            if (['rht_A', 'rht_N', 'rht_B', 'rht_M', 'rht_Q0', 'rht_BQ', 'rht_D1', 'rht_D2', 'rht_p_crush', 'rht_p_lock', 'rht_alpha0', 'rht_n_comp', 'rht_betac', 'rht_deltat', 'rht_f_el_c'].includes(key)) return true;
            if (['kc_auto_generate', 'kc_a0', 'kc_a1', 'kc_a2', 'kc_a0y', 'kc_a1y', 'kc_a2y', 'kc_a1r', 'kc_a2r', 'kc_b1', 'kc_omega'].includes(key)) return true;
            if (['cscm_alpha', 'cscm_theta', 'cscm_lambda', 'cscm_beta', 'cscm_R', 'cscm_X0', 'cscm_W', 'cscm_D1', 'cscm_D2'].includes(key)) return true;
            if (['sg_Y0', 'sg_Ymax', 'sg_beta', 'sg_n', 'sg_bp', 'sg_bT', 'foam_plateau_stress', 'foam_densification_strain', 'foam_alpha', 'foam_hardening', 'jh2_sigma_hel', 'jh2_p_hel', 'jh2_t_max', 'jh2_A', 'jh2_N', 'jh2_B', 'jh2_M', 'jh2_C', 'jh2_D1', 'jh2_D2', 'jh2_K1', 'jh2_K2', 'jh2_K3', 'jh2_beta', 'hb_sigma_ci', 'hb_mi', 'hb_gsi', 'hb_D', 'cap_X0', 'cap_W', 'cap_D1', 'cap_D2', 'cap_R'].includes(key)) return true;
            if (['enable_strain_erosion', 'erosion_strain', 'enable_stress_erosion', 'erosion_stress', 'enable_damage_erosion', 'max_damage', 'enable_timestep_erosion', 'timestep_erosion_factor', 'min_volume_ratio', 'max_volume_ratio'].includes(key)) return true;
            if (['enable_heterogeneity', 'weibull_modulus', 'weibull_scale', 'weibull_ref_volume', 'weibull_corr_length', 'weibull_seed'].includes(key)) return true;
            if (['enable_anisotropy', 'anisotropy_ratio', 'anisotropy_axis', 'anisotropy_dir_x', 'anisotropy_dir_y', 'anisotropy_dir_z'].includes(key)) return true;
        } else {
            // Solid constitutive models: strict per-model allowlists so unrelated parameters never leak into UI
            const commonSolidOverrides = [
                'material_model', 'preset', 'transfer_scheme', 'smooth_plastic_strain', 'enable_crack_splitting', 'mpm_formulation',
                'density', 'youngs_modulus', 'poissons_ratio',
                'failure_strain', 'tensile_failure_stress', 'directional_crack_band', 'nonlocal_radius',
                'enable_strain_erosion', 'erosion_strain', 'enable_stress_erosion', 'erosion_stress',
                'enable_damage_erosion', 'max_damage', 'enable_timestep_erosion', 'timestep_erosion_factor',
                'min_volume_ratio', 'max_volume_ratio', 'enable_cohesive_splitting', 'cohesive_fracture_energy',
                'enable_density_erosion', 'erosion_min_density', 'erosion_min_density_ratio',
                'enable_heterogeneity', 'weibull_modulus', 'weibull_scale', 'weibull_ref_volume', 'weibull_corr_length', 'weibull_seed',
                'enable_anisotropy', 'anisotropy_ratio', 'anisotropy_axis', 'anisotropy_dir_x', 'anisotropy_dir_y', 'anisotropy_dir_z'
            ];
            let allowed: string[] | null = null;
            if (matModel === 'Johnson-Cook + Mie-Grüneisen' || matModel === 'Johnson-Cook') {
                allowed = [
                    ...commonSolidOverrides,
                    'jc_A', 'jc_B', 'jc_n', 'jc_C', 'jc_m', 'jc_eps0_dot',
                    'jc_d1', 'jc_d2', 'jc_d3', 'jc_d4', 'jc_d5',
                    'enable_failed_cohesion', 'failed_bulking_limit',
                    'T_melt', 'T_room', 'initial_temperature', 'Cp',
                    'mg_gamma0', 'mg_c0', 'mg_s'
                ];
            } else if (matModel === 'Hypoelastic') {
                allowed = [...commonSolidOverrides, 'yield_stress', 'hardening_modulus', 'cs_C', 'cs_P'];
            } else if (matModel === 'Yeoh Hyperelastic') {
                allowed = [...commonSolidOverrides, 'yeoh_c10', 'yeoh_c20', 'yeoh_c30', 'k_bulk'];
            } else if (matModel === 'Mooney-Rivlin') {
                allowed = [...commonSolidOverrides, 'mr_c10', 'mr_c01', 'k_bulk'];
            } else if (matModel === 'Concrete Damage Plasticity (CDP)') {
                allowed = [...commonSolidOverrides, 'cdp_f_t0', 'cdp_f_c0', 'cdp_g_f', 'cdp_l_ch', 'fc', 'ft', 'G_f', 'moisture_content', 'dif_cap_compression', 'dif_cap_tension'];
            } else if (matModel === 'Hill48 Anisotropic') {
                allowed = [...commonSolidOverrides, 'hill_F', 'hill_G', 'hill_H', 'hill_L', 'hill_M', 'hill_N', 'hill_sigma_y0', 'hardening_modulus'];
            } else if (matModel === 'RHT Concrete') {
                allowed = [...commonSolidOverrides, 'rht_A', 'rht_N', 'rht_B', 'rht_M', 'rht_Q0', 'rht_BQ', 'rht_D1', 'rht_D2', 'rht_p_crush', 'rht_p_lock', 'rht_alpha0', 'rht_n_comp', 'rht_betac', 'rht_deltat', 'rht_f_el_c', 'fc', 'ft', 'G_f', 'moisture_content', 'dif_cap_compression', 'dif_cap_tension'];
            } else if (matModel === 'Karagozian & Case (K&C)') {
                allowed = [...commonSolidOverrides, 'kc_auto_generate', 'kc_a0', 'kc_a1', 'kc_a2', 'kc_a0y', 'kc_a1y', 'kc_a2y', 'kc_a1r', 'kc_a2r', 'kc_b1', 'kc_omega', 'fc', 'ft', 'G_f', 'moisture_content', 'dif_cap_compression', 'dif_cap_tension'];
            } else if (matModel === 'CSCM Concrete') {
                allowed = [...commonSolidOverrides, 'cscm_alpha', 'cscm_theta', 'cscm_lambda', 'cscm_beta', 'cscm_R', 'cscm_X0', 'cscm_W', 'cscm_D1', 'cscm_D2', 'fc', 'ft', 'G_f', 'moisture_content', 'dif_cap_compression', 'dif_cap_tension'];
            }
            if (allowed && !allowed.includes(key)) return true;

            if (key === 'failure_strain' && (matModel === 'Johnson-Cook + Mie-Grüneisen' || matModel === 'Johnson-Cook')) {
                const hasJcD = Math.abs(Number(parameters['jc_d1']) || 0) > 0 || Math.abs(Number(parameters['jc_d2']) || 0) > 0;
                if (hasJcD) return true;
            }
            if (key === 'failed_bulking_limit' && !parameters['enable_failed_cohesion']) return true;
            if (key === 'cohesive_fracture_energy' && !parameters['enable_cohesive_splitting']) return true;
        }

        if (['afterburn_energy', 'afterburn_fuel_fraction', 'afterburn_stoich_ratio', 'afterburn_ignition_temp', 'afterburn_tau_chem', 'afterburn_c_edc', 'afterburn_tau_expansion', 'afterburn_ambient_o2_fraction'].includes(key) && !parameters['afterburn_enabled']) return true;

        if (key === 'erosion_strain' && !parameters['enable_strain_erosion']) return true;
        if (key === 'erosion_stress' && !parameters['enable_stress_erosion']) return true;
        if (key === 'max_damage' && !parameters['enable_damage_erosion']) return true;
        if (key === 'timestep_erosion_factor' && !parameters['enable_timestep_erosion']) return true;
        if ((key === 'erosion_min_density' || key === 'erosion_min_density_ratio' || key === 'erode_to_fv_grid') && !parameters['enable_density_erosion']) return true;
        if (key === 'nonlocal_radius' && !parameters['directional_crack_band'] && parameters['smooth_plastic_strain'] === 'Disabled') return true;
        if (['weibull_modulus', 'weibull_scale', 'weibull_ref_volume', 'weibull_corr_length', 'weibull_seed'].includes(key) && !parameters['enable_heterogeneity']) return true;
        if ((key === 'anisotropy_ratio' || key === 'anisotropy_axis' || key === 'anisotropy_dir_x' || key === 'anisotropy_dir_y' || key === 'anisotropy_dir_z') && !parameters['enable_anisotropy']) return true;
        if ((key === 'anisotropy_dir_x' || key === 'anisotropy_dir_y' || key === 'anisotropy_dir_z') && parameters['anisotropy_axis'] !== 'Custom') return true;
        if (['kc_a0', 'kc_a1', 'kc_a2', 'kc_a0y', 'kc_a1y', 'kc_a2y', 'kc_a1r', 'kc_a2r', 'kc_b1', 'kc_omega'].includes(key) && parameters['kc_auto_generate'] !== false) return true;
    } else if (nodeType === 'FSICoupler2D' || nodeType === 'FSICoupler3D') {
        if ((key === 'erosion_min_density' || key === 'erosion_min_density_ratio' || key === 'erode_to_fv_grid') && !parameters['enable_density_erosion']) return true;
    } else if (nodeType === 'Charge2D' || nodeType === 'Charge1D') {
        const shape = parameters['charge_shape'] || 'Sphere';
        if ((key === 'charge_height' || key === 'charge_aspect_ratio') && shape !== 'Cylinder') return true;
    } else if (nodeType === 'Charge3D') {
        const shape = parameters['charge_shape'] || 'Sphere';
        if (shape === 'Sphere') {
            if (['charge_height', 'charge_aspect_ratio', 'charge_lx', 'charge_ly', 'charge_lz', 'charge_rot_x', 'charge_rot_y', 'charge_rot_z'].includes(key)) return true;
        } else if (shape === 'Cylinder') {
            if (['charge_lx', 'charge_ly', 'charge_lz'].includes(key)) return true;
        } else if (shape === 'Block') {
            if (['charge_radius', 'charge_height', 'charge_aspect_ratio'].includes(key)) return true;
        }
    } else if (nodeType === 'MPMDomain2D' || nodeType === 'MPMDomain3D') {
        if (key === 'flip_blend' && parameters['velocity_scheme'] !== 'FLIP') return true;
        if (key === 'nonlocal_radius' && (parameters['smooth_plastic_strain'] === false || parameters['smooth_plastic_strain'] === 'Disabled')) return true;
        if (nodeType === 'MPMDomain3D') {
            const method = parameters['contact_method'] || 'Single-Velocity';
            const isBardenhagen = method.includes('Bardenhagen') || method.includes('Multi-Velocity');
            const isDemPrimary = method.includes('DEM') || method.includes('Discrete Element');
            const hasDemToggle = Boolean(parameters['enable_dem_contact']);

            if (!isBardenhagen && (key === 'bardenhagen_grouping_policy' || key === 'bardenhagen_initial_tie')) return true;

            if (isBardenhagen) {
                if (!hasDemToggle && ['dem_contact_mode', 'dem_velocity_threshold', 'dem_contact_scale'].includes(key)) return true;
            } else if (isDemPrimary) {
                if (key === 'enable_dem_contact') return true;
            } else {
                // Single-Velocity
                if (!hasDemToggle && ['dem_contact_mode', 'dem_velocity_threshold', 'dem_friction', 'dem_restitution', 'dem_contact_scale'].includes(key)) return true;
            }
        }
    } else if (nodeType === 'SPHDomain3D') {
        const devStr = String(parameters['device'] || 'gpu').toLowerCase();
        if (['enable_impact_welding', 'smooth_plastic_strain', 'nonlocal_radius'].includes(key)) return true;
        if (ctx.hasDomainMesh3D && ['bc_x_min', 'bc_x_max', 'bc_y_min', 'bc_y_max', 'bc_z_min', 'bc_z_max'].includes(key)) return true;
        if (key === 'ppc' && Number(parameters['particle_spacing'] ?? 0) > 0) return true;
        if (key === 'morton_sort_interval' && (devStr === 'gpu' || devStr === 'cuda')) return true;
        if (key === 'ale_shift_coeff' && parameters['ale_mode'] !== undefined && parameters['ale_mode'] !== 'ALE Shift') return true;
        if ((key === 'av_alpha' || key === 'av_beta') && parameters['flux_scheme'] !== undefined && parameters['flux_scheme'] !== 'Monaghan AV') return true;
        if (key === 'gamma_stab' && parameters['flux_scheme'] === 'Monaghan AV') return true;
        if ((key === 'split_ratio' || key === 'split_capacity_factor' || key === 'max_split_level') && (parameters['enable_gas_splitting'] === false || parameters['enable_gas_splitting'] === 'Disabled')) return true;
        if ((key === 'ambient_pressure' || key === 'hydrostatic_surface_z') && (parameters['enable_hydrostatic_init'] === false || parameters['enable_hydrostatic_init'] === 'Disabled')) return true;
        if (key === 'thermal_diffusivity' && (parameters['enable_thermal_conduction'] === false || parameters['enable_thermal_conduction'] === 'Disabled')) return true;
        if (key === 'timestep_erosion_factor' && (parameters['enable_timestep_erosion'] === false || parameters['enable_timestep_erosion'] === 'Disabled')) return true;
    } else if (nodeType === 'MPMObject2D') {
        const shape = parameters['shape_type'] || 'Rectangle';
        if (shape === 'Rectangle' && key === 'radius') return true;
        if (shape === 'Circle' && (key === 'size_x' || key === 'size_y')) return true;
    } else if (nodeType === 'MPMObject3D' || nodeType === 'SPHObject3D') {
        if (nodeType === 'MPMObject3D' && !ctx.hasSPH && ['ale_mode_override', 'is_rigid', 'is_fixed'].includes(key)) return true;
        const shape = parameters['shape_type'] || 'Box';
        if (shape === 'Box') {
            if (['radius', 'inner_radius', 'height', 'stl_file', 'scale_x', 'scale_y', 'scale_z', 'origin_mode', 'voxelization_method'].includes(key)) return true;
        } else if (shape === 'Sphere') {
            if (['size_x', 'size_y', 'size_z', 'inner_radius', 'height', 'stl_file', 'scale_x', 'scale_y', 'scale_z', 'origin_mode', 'rot_x', 'rot_y', 'rot_z', 'voxelization_method'].includes(key)) return true;
        } else if (shape === 'Cylinder') {
            if (['size_x', 'size_y', 'size_z', 'stl_file', 'scale_x', 'scale_y', 'scale_z', 'origin_mode', 'voxelization_method'].includes(key)) return true;
        } else if (shape === 'STL') {
            if (['size_x', 'size_y', 'size_z', 'radius', 'inner_radius', 'height', 'clip_z_min', 'clip_z_max'].includes(key)) return true;
        }
    } else if (nodeType === 'MPMContactCoupler3D') {
        if (key === 'coupler_group_tag' && parameters['coupler_mode'] === 'Independent (Bardenhagen)') return true;
    } else if (nodeType === 'FEMDomain3D') {
        const scheme = parameters['integration_scheme'] || 'OnePointFB';
        if ((scheme === 'FullGauss8' || scheme === 'SelectiveReduced') && (key === 'hourglass_model' || key === 'hourglass_coeff')) return true;
        if (key === 'node_merge_tolerance' && !parameters['merge_coincident_nodes']) return true;
        if (key === 'cohesive_fracture_energy' && !parameters['enable_cohesive_splitting']) return true;
        if (key === 'mpm_particles_per_failed_element' && !parameters['convert_failed_elements_to_mpm']) return true;
        if (key === 'material_heterogeneity' && !parameters['enable_heterogeneity']) return true;
        if (['debris_velocity_smoothing', 'debris_clumping', 'debris_max_clump_size'].includes(key) && !parameters['convert_failed_elements_to_mpm']) return true;
        if (['anisotropy_ratio', 'anisotropy_axis', 'anisotropy_dir_x', 'anisotropy_dir_y', 'anisotropy_dir_z'].includes(key) && !parameters['enable_anisotropy']) return true;
        if (['anisotropy_dir_x', 'anisotropy_dir_y', 'anisotropy_dir_z'].includes(key) && parameters['anisotropy_axis'] !== 'Custom') return true;
        if (key === 'nonlocal_radius' && !parameters['enable_directional_crack_band']) return true;
    } else if (nodeType === 'FEMObject3D') {
        if (key === 'mesh_source') return true;
        const shape = parameters['shape_type'] || (parameters['mesh_source'] === 'Cylinder Generator' ? 'Cylinder' : (parameters['mesh_source'] === 'STL Surface Mesh' ? 'STL' : (parameters['mesh_source'] === 'LS-DYNA Keyword File' ? 'LS-DYNA File' : 'Box')));
        if (shape === 'Box' || shape === 'Plate') {
            if (['radius', 'inner_radius', 'height', 'k_file', 'stl_file', 'scale_x', 'scale_y', 'scale_z'].includes(key)) return true;
        } else if (shape === 'Cylinder') {
            if (['size_x', 'size_y', 'size_z', 'ny', 'k_file', 'stl_file', 'scale_x', 'scale_y', 'scale_z'].includes(key)) return true;
        } else if (shape === 'Sphere') {
            if (['size_x', 'size_y', 'size_z', 'height', 'ny', 'nz', 'rot_x', 'rot_y', 'rot_z', 'k_file', 'stl_file', 'scale_x', 'scale_y', 'scale_z'].includes(key)) return true;
        } else if (shape === 'STL') {
            if (['size_x', 'size_y', 'size_z', 'radius', 'inner_radius', 'height', 'k_file'].includes(key)) return true;
        } else if (shape === 'LS-DYNA File') {
            if (['size_x', 'size_y', 'size_z', 'radius', 'inner_radius', 'height', 'nx', 'ny', 'nz', 'origin_mode', 'stl_file'].includes(key)) return true;
        }
        const objErosionOverride = parameters['erosion_source'] === 'Override Object';
        const objErosionKeys = ['enable_strain_erosion', 'erosion_strain', 'enable_stress_erosion', 'erosion_stress', 'enable_damage_erosion', 'max_damage', 'enable_timestep_erosion', 'timestep_erosion_factor', 'min_volume_ratio', 'max_volume_ratio', 'enable_cohesive_splitting', 'cohesive_fracture_energy'];
        if (!objErosionOverride && objErosionKeys.includes(key)) return true;
        if (objErosionOverride) {
            if (key === 'erosion_strain' && !parameters['enable_strain_erosion']) return true;
            if (key === 'erosion_stress' && !parameters['enable_stress_erosion']) return true;
            if (key === 'max_damage' && !parameters['enable_damage_erosion']) return true;
            if (key === 'timestep_erosion_factor' && !parameters['enable_timestep_erosion']) return true;
            if (key === 'cohesive_fracture_energy' && !parameters['enable_cohesive_splitting']) return true;
        }
    } else if (nodeType === 'FEMFSICoupler3D') {
        if ((key === 'vacuum_density' || key === 'vacuum_pressure') && !parameters['erosion_venting']) return true;
    } else if (nodeType === 'VTKOutput') {
        const triggerType = parameters['trigger_type'] || 'Step Interval';
        if ((triggerType === 'Step Interval' || triggerType === 'step') && key === 'time_interval') return true;
        if ((triggerType === 'Time Interval' || triggerType === 'time') && key === 'step_interval') return true;
        if (parameters['vtk_format'] === 'ASCII' && (key === 'compression_level' || key === 'float_precision')) return true;
        if (parameters['vtk_format'] === 'XDMF + HDF5' && key === 'mpm_topology') return true;

        // Model-level physics dependencies (Directive: don't display params that are not relevant to the current setup)
        if (!ctx.hasFEM && (key === 'export_fem' || key.startsWith('qty_fem_'))) return true;
        if (!ctx.hasMPM && (key === 'export_mpm' || key === 'export_mpm_density_grid' || key === 'mpm_topology' || key.startsWith('qty_mpm_'))) return true;
        if (!ctx.hasCFD && (
            key === 'export_cfd_2d' || key === 'export_slices' || key === 'export_volumes' ||
            ['qty_pressure', 'qty_density', 'qty_velocity', 'qty_energy', 'qty_reacted', 'qty_unreacted', 'qty_air', 'qty_materials', 'qty_water', 'qty_soil', 'qty_overpressure', 'qty_impulse'].includes(key)
        )) return true;
        if (!ctx.hasObstacles && (
            ['export_obstacles', 'export_stl_faces', 'stl_outside_domain', 'tessellate_stl_faces', 'tessellation_max_edge'].includes(key)
        )) return true;
        if (!ctx.hasEnergetic && (key === 'qty_reacted' || key === 'qty_unreacted')) return true;
        if (!ctx.hasWater && key === 'qty_water') return true;
        if (!ctx.hasSoil && key === 'qty_soil') return true;

        // Node options dependencies
        if (parameters['export_fem'] === false && key.startsWith('qty_fem_')) return true;
        if (parameters['export_mpm'] === false && (key === 'mpm_topology' || key.startsWith('qty_mpm_'))) return true;
        if (parameters['export_stl_faces'] === false && (key === 'stl_outside_domain' || key === 'tessellate_stl_faces' || key === 'tessellation_max_edge')) return true;
        if (parameters['tessellate_stl_faces'] === false && key === 'tessellation_max_edge') return true;

        // Spatial dimension dependencies
        if (!ctx.is3D && (
            key === 'export_slices' || key === 'export_volumes' || key === 'export_obstacles' || key === 'export_stl_faces' || key === 'stl_outside_domain' || key === 'tessellate_stl_faces' || key === 'tessellation_max_edge' || key === 'export_fem' || key === 'export_mpm' || key === 'export_mpm_density_grid' ||
            key.startsWith('qty_fem_') || key.startsWith('qty_mpm_') ||
            key.startsWith('roi_') || key === 'volume_stride' || key === 'slice_stride'
        )) return true;
        if (ctx.is3D && key === 'export_cfd_2d') return true;

        // ROI bounds & strides
        if (['roi_xmin', 'roi_xmax', 'roi_ymin', 'roi_ymax', 'roi_zmin', 'roi_zmax', 'volume_stride', 'slice_stride'].includes(key) && !parameters['roi_enabled']) return true;
    } else if (nodeType === 'Telemetry3DViewport') {
        if (!ctx.hasFEM && ['showFEMMesh', 'femSolid', 'femWireframe', 'femQuantity', 'femColormap', 'femOpacity', 'showRebar', 'showBeams'].includes(key)) return true;
        if (parameters['showFEMMesh'] === false && ['femSolid', 'femWireframe', 'femQuantity', 'femColormap', 'femOpacity'].includes(key)) return true;
        if (!ctx.hasRebar && key === 'showRebar') return true;
        if (!ctx.hasBeams && key === 'showBeams') return true;

        if (!ctx.hasMPM && ['showMPMParticles', 'mpmParticleDiameter', 'mpmParticleSize', 'mpmParticleQuantity', 'mpmParticleColormap', 'mpmParticleOpacity', 'mpmParticleAutoScale', 'mpmParticleLogScale', 'mpmParticleMinVal', 'mpmParticleMaxVal'].includes(key)) return true;
        if (parameters['showMPMParticles'] === false && ['mpmParticleDiameter', 'mpmParticleSize', 'mpmParticleQuantity', 'mpmParticleColormap', 'mpmParticleOpacity', 'mpmParticleAutoScale', 'mpmParticleLogScale', 'mpmParticleMinVal', 'mpmParticleMaxVal'].includes(key)) return true;

        if (!ctx.hasObstacles && key === 'show_stl') return true;
        if (!ctx.hasGauges && key === 'show_gauges') return true;
        if (!ctx.hasCFD && ['representation_mode', 'colormap', 'opacity'].includes(key)) return true;
    } else if (nodeType === 'CFDSolver3D') {
        if (parameters['init_mode'] !== 'Hydrostatic_Stratified_3D' && ['water_surface_z', 'seabed_surface_z', 'k0_earth_pressure'].includes(key)) return true;
    } else if (nodeType === 'CFDSolver2D') {
        if (parameters['mesh_type'] !== 'amr' && ['amr_max_levels', 'amr_threshold', 'amr_coarsen_ratio'].includes(key)) return true;
    } else if (nodeType === 'DomainMesh') {
        if (['dimension', 'x_min_bc', 'x_max_bc', 'y_min_bc', 'y_max_bc', 'z_min_bc', 'z_max_bc'].includes(key)) return true;
    } else if (nodeType === 'DomainMesh2D' || nodeType === 'SparseDomainMesh2D') {
        const isAxisym = parameters['coordinate_system'] === 'Axisymmetric';
        if (isAxisym && ['xmin', 'xmax', 'ymin', 'ymax', 'bc_x_min', 'bc_x_max'].includes(key)) return true;
        if (!isAxisym && ['min_r', 'max_r', 'min_z', 'max_z', 'bc_r_min', 'bc_r_max'].includes(key)) return true;
    } else if (nodeType === 'VirtualGauges') {
        if (key === 'storage_backend') return true;
        if (parameters['export_ascii'] === false && ['ascii_delimiter', 'ascii_precision', 'include_header'].includes(key)) return true;
        if (parameters['export_ascii'] === false && !parameters['export_binary'] && !parameters['export_hdf5'] && ['output_dir', 'custom_filename'].includes(key)) return true;
        if (!ctx.hasEnergetic && (key === 'qty_reacted' || key === 'qty_unreacted')) return true;
    } else if (['RemapNode', 'Remap1DTo2DNode', 'Remap1DTo3DNode', 'Remap2DTo3DNode', 'Remap3DTo3DNode'].includes(nodeType)) {
        if (['trigger_type', 'trigger_val', 'remap_time', 'target_cell_size', 'interpolation_method', 'center_x', 'center_y', 'center_z', 'z_offset'].includes(key)) return true;
    }

    return false;
}

export function getNodeSectionInfo(
    key: string,
    nodeType: string,
    parameters: Record<string, any>,
    is3D: boolean = false
): NodeSectionInfo | null {
    if (nodeType === 'Material') {
        const matModel = parameters['material_model'] || 'Hypoelastic';
        const isEnergetic = ['JWL Programmed Burn', 'Lee-Tarver Ignition & Growth', 'CREST Reactive Burn', 'Davis Reactive Burn'].includes(matModel);

        if (isEnergetic) {
            if (key === 'transfer_scheme') return { title: 'MPM TRANSFER SCHEME [MPM ONLY]', color: '#c084fc', defaultCollapsed: false };
            if (key === 'solid_model') return { title: 'PILLAR 1: SOLID REACTANT EOS [MPM · FV]', color: '#38bdf8', defaultCollapsed: false };
            if (key === 'burn_model') return { title: 'PILLAR 2: REACTION KINETICS [MPM · FV]', color: '#fb923c', defaultCollapsed: false };
            if (key === 'product_model') return { title: 'PILLAR 3: DETONATION PRODUCTS EOS [MPM · FV]', color: '#ef4444', defaultCollapsed: false };
            if (key === 'afterburn_enabled') return { title: 'AFTERBURN & AEROBIC COMBUSTION [FV ONLY]', color: '#f59e0b', defaultCollapsed: false };
            if (key === 'enable_density_erosion') return { title: 'LOW-DENSITY PARTICLE EROSION & FV HANDOFF [MPM · FV]', color: '#10b981', defaultCollapsed: false };
            return null;
        }

        if (key === 'transfer_scheme') return { title: 'MPM TRANSFER SCHEME [MPM ONLY]', color: '#c084fc', defaultCollapsed: false };
        if (key === 'atm_pressure') return { title: 'AMBIENT THERMODYNAMICS [FV ONLY]', color: '#fbbf24', defaultCollapsed: false };
        if (key === 'rho') return { title: 'JWL DETONATION STATE [FV ONLY]', color: '#fbbf24', defaultCollapsed: false };
        if (key === 'jwl_A') return { title: 'JWL EQUATION OF STATE [FV ONLY]', color: '#fbbf24', defaultCollapsed: false };
        if (key === 'afterburn_enabled') return { title: 'AFTERBURN & AEROBIC COMBUSTION [FV ONLY]', color: '#f59e0b', defaultCollapsed: false };
        if (key === 'ideal_rho_0') return { title: 'IDEAL GAS BLAST CHARGE [FV ONLY]', color: '#fbbf24', defaultCollapsed: false };
        if (key === 'density') return { title: 'ELASTICITY & MASS [MPM · FEM]', color: '#60a5fa', defaultCollapsed: false };
        if (key === 'yield_stress') return { title: 'PLASTIC YIELD & HARDENING [MPM · FEM]', color: '#60a5fa', defaultCollapsed: false };
        if (key === 'fc') return { title: 'CONCRETE CORE & FRACTURE [MPM · FEM]', color: '#60a5fa', defaultCollapsed: false };
        if (key === 'failure_strain' || (key === 'tensile_failure_stress' && parameters['material_model'] === 'Linear Elastic')) {
            return { title: 'CONSTITUTIVE FAILURE & SPALL [MPM · FEM]', color: '#60a5fa', defaultCollapsed: false };
        }
        if (key === 'jc_A') return { title: 'JOHNSON-COOK VISCOPLASTICITY [MPM · FEM]', color: '#60a5fa', defaultCollapsed: false };
        if (key === 'mg_gamma0') return { title: 'MIE-GRÜNEISEN SHOCK EOS [MPM · FEM]', color: '#60a5fa', defaultCollapsed: true };
        if (key === 'davis_c0') return { title: 'DAVIS SOLID REACTANT EOS [MPM · FV]', color: '#22d3ee', defaultCollapsed: true };
        if (key === 'davis_a') return { title: 'DAVIS DETONATION PRODUCT EOS [MPM · FV]', color: '#22d3ee', defaultCollapsed: true };
        if (key === 'crest_b1') return { title: 'CREST REACTION KINETICS [MPM · FV]', color: '#22d3ee', defaultCollapsed: true };
        if (key === 'burn_zone_cells' || (key === 'det_vel' && parameters['material_model'] === 'JWL Programmed Burn')) {
            return { title: 'PROGRAMMED BURN WAVEFRONT KINETICS [MPM · FV]', color: '#fb923c', defaultCollapsed: false };
        }
        if (key === 'lt_I') {
            return { title: 'LEE-TARVER IGNITION & GROWTH KINETICS [MPM · FV]', color: '#f97316', defaultCollapsed: false };
        }
        if (key === 'jwl_A' && (parameters['material_model'] === 'JWL Programmed Burn' || parameters['material_model'] === 'Lee-Tarver Ignition & Growth')) {
            return { title: 'JWL DETONATION PRODUCT GAS EOS [MPM · FV]', color: '#ef4444', defaultCollapsed: false };
        }
        if (key === 'yeoh_c10') return { title: 'YEOH STRAIN ENERGY POTENTIAL [MPM · FEM]', color: '#ec4899', defaultCollapsed: false };
        if (key === 'mr_c10') return { title: 'MOONEY-RIVLIN STRAIN ENERGY [MPM · FEM]', color: '#ec4899', defaultCollapsed: false };
        if (key === 'cdp_f_t0') return { title: 'CONCRETE DAMAGE PLASTICITY (CDP) [MPM · FEM]', color: '#60a5fa', defaultCollapsed: false };
        if (key === 'hill_F') return { title: 'HILL48 ORTHOTROPIC ANISOTROPY [MPM · FEM]', color: '#38bdf8', defaultCollapsed: false };
        if (key === 'tait_gamma') return { title: 'TAIT WATER EQUATION OF STATE [MPM · FEM · FV]', color: '#06b6d4', defaultCollapsed: false };
        if (key === 'rht_A') return { title: 'RHT ENVELOPES & POROUS EOS [MPM · FEM]', color: '#60a5fa', defaultCollapsed: true };
        if (key === 'kc_auto_generate' || key === 'kc_a0') return { title: 'K&C DAMAGE PLASTICITY [MPM · FEM]', color: '#60a5fa', defaultCollapsed: true };
        if (key === 'cscm_alpha') return { title: 'CSCM SMOOTH CAP & DAMAGE [MPM · FEM]', color: '#60a5fa', defaultCollapsed: true };
        if (key === 'enable_strain_erosion' || (key === 'enable_density_erosion' && matModel === 'Tait Water')) return { title: 'ELEMENT & PARTICLE EROSION [FEM · MPM · FV]', color: '#f59e0b', defaultCollapsed: true };
        if (key === 'enable_heterogeneity') return { title: 'WEIBULL HETEROGENEITY [MPM · FEM]', color: '#c084fc', defaultCollapsed: true };
        if (key === 'enable_anisotropy') return { title: 'DIRECTIONAL ANISOTROPY [MPM · FEM]', color: '#38bdf8', defaultCollapsed: true };
    } else if (nodeType === 'FSICoupler2D' || nodeType === 'FSICoupler3D') {
        if (key === 'enable_density_erosion') return { title: 'MPM-TO-FV PARTICLE EROSION HANDOFF', color: '#10b981', defaultCollapsed: false };
    } else if (nodeType === 'DomainMesh' || nodeType === 'DomainMesh2D' || nodeType === 'SparseDomainMesh2D' || nodeType === 'DomainMesh3D' || nodeType === 'SparseDomainMesh3D') {
        if (key === 'cell_size' || key === 'nx') return { title: 'GRID RESOLUTION', color: '#569cd6', defaultCollapsed: false };
        if (key === 'left_bc' || key === 'bc_x_min' || key === 'bc_r_min' || key === 'x_min_bc') return { title: 'BOUNDARY CONDITIONS', color: '#569cd6', defaultCollapsed: false };
        if (key.startsWith('lysmer_')) return { title: 'LYSMER-KUHLEMEYER ABSORBING DASHPOTS', color: '#10b981', defaultCollapsed: false };
    } else if (nodeType === 'Charge1D' || nodeType === 'Charge2D' || nodeType === 'Charge3D') {
        if (key === 'ppc') return { title: 'PARTICLE DISCRETIZATION', color: '#c084fc', defaultCollapsed: false };
        if (key === 'charge_r' || key === 'charge_x' || key === 'charge_radius') return { title: 'GEOMETRY & POSITIONING', color: '#fbbf24', defaultCollapsed: false };
    } else if (['RemapNode', 'Remap1DTo2DNode', 'Remap1DTo3DNode', 'Remap2DTo3DNode', 'Remap3DTo3DNode'].includes(nodeType)) {
        if (key === 'source_model_id' || key === 'target_solver') return { title: 'PIPELINE SOURCE & TARGET COUPLING', color: '#38bdf8', defaultCollapsed: false };
        if (key === 'explosive_r' || key === 'explosive_x' || key === 'remap_radius') return { title: 'SPATIAL BURST ORIGIN & CUTOFF RADIUS', color: '#fbbf24', defaultCollapsed: false };
    } else if (nodeType === 'VirtualGauges') {
        if (key === 'export_ascii') return { title: 'DISK EXPORT & ARCHIVAL', color: '#38bdf8', defaultCollapsed: false };
        if (key === 'qty_pressure') return { title: 'RECORDED PHYSICAL CHANNELS', color: '#f59e0b', defaultCollapsed: true };
    } else if (nodeType === 'CFDSolver' || nodeType === 'CFDSolver2D' || nodeType === 'CFDSolver3D') {
        if (key === 'space_time_scheme') return { title: 'NUMERICAL INTEGRATION', color: '#569cd6', defaultCollapsed: false };
        if (key === 'mesh_type') return { title: 'ADAPTIVE MESH REFINEMENT (AMR)', color: '#c084fc', defaultCollapsed: false };
        if (key === 'plot_stride') return { title: 'TELEMETRY & REFRESH', color: '#569cd6', defaultCollapsed: true };
    } else if (nodeType === 'MPMDomain2D' || nodeType === 'MPMDomain3D') {
        if (key === 'particle_distribution') return { title: 'PARTICLE DISCRETIZATION', color: '#c084fc', defaultCollapsed: false };
        if (key === 'velocity_scheme') return { title: 'KINEMATICS & TIME STEPPING', color: '#c084fc', defaultCollapsed: false };
        if (key === 'contact_method') return { title: 'MULTI-BODY & PARTICLE CONTACT MECHANICS', color: '#c084fc', defaultCollapsed: false };
    } else if (nodeType === 'SPHDomain3D') {
        if (key === 'kernel_type') return { title: 'MESHLESS KERNEL & RIEMANN SHOCK CAPTURING', color: '#22d3ee', defaultCollapsed: false };
        if (key === 'time_integrator') return { title: 'ALE KINEMATICS & TIME INTEGRATION', color: '#06b6d4', defaultCollapsed: false };
        if (key === 'particle_distribution') return { title: 'PARTICLE SPACING & SMOOTHING LENGTH', color: '#4ec9b0', defaultCollapsed: false };
        if (key === 'contact_friction') return { title: 'MULTI-BODY CONTACT, THERMAL & REGULARIZATION', color: '#c084fc', defaultCollapsed: true };
        if (key === 'enable_hydrostatic_init' || key === 'gravity_x') return { title: 'GRAVITY & HYDROSTATIC EQUILIBRIUM', color: '#38bdf8', defaultCollapsed: true };
        if (key === 'bc_x_min') return { title: 'DOMAIN TRUNCATION & BOUNDARY PLANES', color: '#569cd6', defaultCollapsed: true };
    } else if (nodeType === 'MPMObject2D' || nodeType === 'MPMObject3D' || nodeType === 'SPHObject3D') {
        if (nodeType === 'SPHObject3D' && key === 'ale_mode_override') return { title: 'SPH BODY KINEMATICS & CONSTRAINTS', color: '#22d3ee', defaultCollapsed: false };
        if (key === 'particle_distribution' || key === 'boundary_filling' || key === 'ppc') return { title: 'PARTICLE DISCRETIZATION & SEEDING', color: '#c084fc', defaultCollapsed: false };
        if (key === 'pos_x' || key === 'size_x' || key === 'radius' || key === 'stl_file' || key === 'shape_type' || key === 'voxelization_method' || key === 'origin_mode') return { title: 'SPATIAL EXTENT & GEOMETRY', color: '#c084fc', defaultCollapsed: false };
        if (key === 'vel_x') return { title: 'INITIAL VELOCITY & MOTION', color: '#c084fc', defaultCollapsed: true };
    } else if (nodeType === 'MPMContactCoupler3D') {
        if (key === 'target_domain' || key === 'coupler_mode') return { title: 'BARDENHAGEN VELOCITY FIELD COUPLING', color: '#c084fc', defaultCollapsed: false };
    } else if (nodeType === 'STLGeometry') {
        if (key === 'stl_file') return { title: 'CAD FILE & VOXELIZATION', color: '#569cd6', defaultCollapsed: false };
        if (key === 'origin_mode') return { title: 'TRANSFORM & ORIENTATION', color: '#c084fc', defaultCollapsed: false };
    } else if (nodeType === 'FEMDomain3D') {
        if (key === 'integration_scheme') return { title: 'ELEMENT FORMULATION & VISCOSITY', color: '#38bdf8', defaultCollapsed: false };
        if (key === 'enable_cohesive_splitting' || (key === 'enable_directional_crack_band' && parameters['enable_cohesive_splitting'] === undefined)) return { title: 'COHESIVE FRACTURE & DAMAGE REGULARIZATION', color: '#38bdf8', defaultCollapsed: true };
        if (key === 'rebar_formulation') return { title: 'CONTACT & REBAR', color: '#38bdf8', defaultCollapsed: true };
        if (key === 'enable_heterogeneity') return { title: 'MICROSTRUCTURE & DEBRIS', color: '#c084fc', defaultCollapsed: true };
        if (key === 'enable_anisotropy') return { title: 'DIRECTIONAL ANISOTROPY', color: '#38bdf8', defaultCollapsed: true };
    } else if (nodeType === 'FEMObject3D') {
        if (key === 'material' || key === 'element_topology' || key === 'shape_type' || key === 'origin_mode' || key === 'boundary_condition') {
            return { title: 'STRUCTURAL TOPOLOGY & BOUNDARIES', color: '#38bdf8', defaultCollapsed: false };
        }
        if (key === 'pos_x' || key === 'size_x' || key === 'radius' || key === 'height') {
            return { title: 'GEOMETRY & SPATIAL EXTENT', color: '#38bdf8', defaultCollapsed: false };
        }
        if (key === 'nx' || key === 'ny' || key === 'nz') {
            return { title: 'MESH DISCRETIZATION & SUBDIVISIONS', color: '#38bdf8', defaultCollapsed: false };
        }
        if (key === 'stl_file' || key === 'k_file' || key === 'scale_x' || key === 'rot_x') {
            return { title: 'EXTERNAL CAD & LS-DYNA INGESTION', color: '#38bdf8', defaultCollapsed: true };
        }
        if (key === 'vel_x') {
            return { title: 'INITIAL VELOCITY & DYNAMICS', color: '#38bdf8', defaultCollapsed: true };
        }
        if (key === 'erosion_source' || key === 'enable_strain_erosion' || key === 'min_volume_ratio') {
            return { title: 'OBJECT EROSION OVERRIDE', color: '#f59e0b', defaultCollapsed: true };
        }
    } else if (nodeType === 'FEMBeam3D' || nodeType === 'FEMRebar3D') {
        if (key === 'target_domain' || key === 'material') {
            return { title: 'DOMAIN & MATERIAL ASSIGNMENT', color: '#38bdf8', defaultCollapsed: false };
        }
        if (key === 'node1_x' || key === 'node2_x' || key === 'radius' || key === 'diameter' || key === 'cross_section_area' || key === 'failure_strain') {
            return { title: '3D ENDPOINTS, CROSS-SECTION & FAILURE', color: '#38bdf8', defaultCollapsed: false };
        }
    } else if (nodeType === 'FEMFSICoupler3D' || nodeType === 'FSICoupler2D' || nodeType === 'FSICoupler3D') {
        if (key === 'coupling_scheme') return { title: 'FSI INTERFACE FORMULATION', color: '#22d3ee', defaultCollapsed: false };
        if (key === 'erosion_venting') return { title: 'EROSION VENTING & CAVITY', color: '#22d3ee', defaultCollapsed: true };
    } else if (nodeType === 'VTKOutput') {
        if (key === 'export_slices') return { title: 'DOMAINS & TARGETS', color: '#00e5ff', defaultCollapsed: true };
        if (key === 'qty_pressure') return { title: 'CFD EULERIAN FIELDS', color: '#00e5ff', defaultCollapsed: true };
        if (key === 'qty_fem_stress') return { title: 'SOLID FEM FIELDS', color: '#00e5ff', defaultCollapsed: true };
        if (key === 'qty_mpm_stress') return { title: 'SOLID MPM FIELDS', color: '#00e5ff', defaultCollapsed: true };
        if (key === 'roi_enabled') return { title: 'ROI BOUNDS & STRIDES', color: '#00e5ff', defaultCollapsed: true };
    } else if (nodeType === 'MarineHarbourDomain') {
        if (key === 'space_time_scheme' || key === 'flux_scheme' || key === 'cfl' || key === 'device' || key === 'precision' || key === 'endtime' || key === 'init_mode') {
            return { title: 'NUMERICAL SOLVER & HARDWARE', color: '#569cd6', defaultCollapsed: false };
        }
        if (key === 'water_surface_z' || key === 'seabed_surface_z' || key === 'gravity_z' || key === 'k0_earth_pressure' || key === 'ambient_air_material' || key === 'seawater_material' || key === 'water_material') {
            return { title: 'MARINE MULTI-ZONE STRATIFICATION', color: '#0ea5e9', defaultCollapsed: false };
        }
        if (key === 'water_discretization_mode' || key === 'nearfield_sleeve_radius' || key === 'nearfield_ppc' || key === 'vertical_sleeve_breach' || key === 'weber_breakup_threshold' || key === 'show_water_sleeve') {
            return { title: 'NEAR-FIELD MPM WATER SLEEVE', color: '#a855f7', defaultCollapsed: false };
        }
        if (key === 'seabed_mesh_type' || key === 'seabed_foundation' || key === 'crater_bed_width' || key === 'crater_bed_depth' || key === 'undex_coupling_method' || key === 'explosive_charge' || key === 'connected_detonators' || key === 'show_soil_mpm') {
            return { title: 'SEABED & FOUNDATION COUPLING', color: '#f97316', defaultCollapsed: false };
        }
    } else if (nodeType === 'TelemetryText') {
        if (key === 'stream_layout') return { title: 'LAYOUT & STREAM DENSITY', color: '#38bdf8', defaultCollapsed: false };
        if (key === 'show_timing_breakdown') return { title: 'METRIC & TIMING BREAKDOWN COLUMNS', color: '#34d399', defaultCollapsed: false };
        if (key === 'font_size') return { title: 'TYPOGRAPHY & BUFFER SIZING', color: '#a78bfa', defaultCollapsed: false };
    }
    return null;
}

