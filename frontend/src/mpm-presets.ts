export interface MPMMaterialParams {
    density: number;
    youngs_modulus: number;
    poissons_ratio: number;
    yield_stress: number;
    hardening_modulus: number;
    failure_strain: number;
    tensile_failure_stress: number;
    enable_strain_erosion?: boolean;
    erosion_strain?: number;
    enable_stress_erosion?: boolean;
    erosion_stress?: number;
    enable_timestep_erosion?: boolean;
    timestep_erosion_factor?: number;
    jc_A: number;
    jc_B: number;
    jc_n: number;
    jc_C: number;
    jc_m: number;
    jc_d1?: number;
    jc_d2?: number;
    jc_d3?: number;
    jc_d4?: number;
    jc_d5?: number;
    /** Intentionally NOT a preset property: a material preset must never decide the numerical transfer scheme (see transfer-scheme.ts). */
    transfer_scheme?: never;
    weibull_modulus?: number;
    weibull_scale?: number;
    weibull_ref_volume?: number;
    weibull_corr_length?: number;
    weibull_seed?: number;
    T_melt: number;
    T_room: number;
    Cp: number;
    mg_gamma0: number;
    mg_c0: number;
    mg_s: number;
    // Hyperelastic Models (Yeoh & Mooney-Rivlin)
    yeoh_c10?: number;
    yeoh_c20?: number;
    yeoh_c30?: number;
    mr_c10?: number;
    mr_c01?: number;
    k_bulk?: number;
    // Concrete Damage Plasticity (CDP)
    cdp_f_t0?: number;
    cdp_f_c0?: number;
    cdp_g_f?: number;
    cdp_l_ch?: number;
    // Hill48 Orthotropic Plasticity
    hill_F?: number;
    hill_G?: number;
    hill_H?: number;
    hill_L?: number;
    hill_M?: number;
    hill_N?: number;
    hill_sigma_y0?: number;
    // Drucker-Prager / Mohr-Coulomb Geomaterial Strength
    friction_angle?: number;
    cohesion?: number;
    dilation_angle?: number;
    tensile_cutoff?: number;
    // Tait Water & Shock Fluid EOS
    tait_gamma?: number;
    tait_B?: number;
    tait_rho0?: number;
    tait_c0?: number;
    tait_p_cav?: number;
    tait_p0?: number;
    tait_viscosity?: number;
    tait_variant?: number;
    tait_variant_str?: string;
    tait_gruneisen?: number;
    bulk_viscosity_b1?: number;
    bulk_viscosity_b2?: number;
    // Directional Crack Band & Non-Local Damage
    directional_crack_band?: boolean;
    nonlocal_radius?: number;
    // Concrete Core Properties
    fc?: number;
    ft?: number;
    G_f?: number;
    moisture_content?: number;
    dif_cap_compression?: number;
    dif_cap_tension?: number;
    // RHT Concrete
    rht_A?: number;
    rht_N?: number;
    rht_B?: number;
    rht_M?: number;
    rht_Q0?: number;
    rht_BQ?: number;
    rht_D1?: number;
    rht_D2?: number;
    rht_p_crush?: number;
    rht_p_lock?: number;
    rht_alpha0?: number;
    rht_n_comp?: number;
    rht_betac?: number;
    rht_deltat?: number;
    // K&C Concrete
    kc_auto_generate?: boolean;
    kc_a0?: number;
    kc_a1?: number;
    kc_a2?: number;
    kc_a0y?: number;
    kc_a1y?: number;
    kc_a2y?: number;
    kc_a1r?: number;
    kc_a2r?: number;
    kc_b1?: number;
    kc_omega?: number;
    // CSCM Concrete
    cscm_alpha?: number;
    cscm_theta?: number;
    cscm_lambda?: number;
    cscm_beta?: number;
    cscm_R?: number;
    cscm_X0?: number;
    cscm_W?: number;
    cscm_D1?: number;
    cscm_D2?: number;
    // Davis Solid Reactant
    davis_c0?: number;
    davis_s1?: number;
    davis_gamma0?: number;
    davis_cv?: number;
    davis_t0?: number;
    davis_rho0?: number;
    // Davis Product Gas
    davis_a?: number;
    davis_b?: number;
    davis_k?: number;
    davis_vc?: number;
    davis_pc?: number;
    davis_q_det?: number;
    // CREST Reaction Kinetics
    crest_b1?: number;
    crest_c1?: number;
    crest_m1?: number;
    crest_b2?: number;
    crest_c2?: number;
    crest_c3?: number;
    crest_m2?: number;
    crest_s0?: number;
    crest_s_threshold?: number;
    // AWE CREST (Handley 2006 / Cartwright 2016); crest_awe_c0 > 0 activates the finite-strain model
    crest_awe_K0s?: number;
    crest_awe_A1?: number;
    crest_awe_A2?: number;
    crest_awe_A3?: number;
    crest_awe_B1?: number;
    crest_awe_B2?: number;
    crest_awe_B3?: number;
    crest_awe_fc?: number;
    crest_awe_delta?: number;
    crest_awe_Gamma1?: number;
    crest_awe_Gamma2?: number;
    crest_awe_gamma00?: number;
    crest_awe_m?: number;
    crest_awe_c0?: number;
    crest_awe_c1?: number;
    crest_awe_c2?: number;
    crest_awe_c3?: number;
    crest_awe_c6?: number;
    crest_awe_c8?: number;
    crest_awe_c9?: number;
    crest_awe_c10?: number;
    crest_awe_c11?: number;
    crest_awe_c12?: number;
    crest_awe_c13?: number;
    // Ideal Gas CFD
    atm_pressure?: number;
    atm_temperature?: number;
    gamma?: number;
    // JWL CFD & Programmed Burn
    composition?: string;
    rho?: number;
    detonation_energy?: number;
    det_vel?: number;
    jwl_A?: number;
    jwl_B?: number;
    jwl_R1?: number;
    jwl_R2?: number;
    jwl_omega?: number;
    burn_zone_cells?: number;
    tau_burn_min?: number;
    // Lee-Tarver Ignition & Growth Kinetics
    lt_I?: number;
    lt_a?: number;
    lt_b?: number;
    lt_x?: number;
    lt_G1?: number;
    lt_c?: number;
    lt_d?: number;
    lt_y?: number;
    lt_G2?: number;
    lt_e?: number;
    lt_g?: number;
    lt_z?: number;
    lt_F_ig_max?: number;
    lt_F_G1_max?: number;
    lt_F_G2_min?: number;
    // Unreacted-explosive JWL EOS (solid_model = 'Unreacted JWL (Lee-Tarver)'), strict SI
    jwlr_A?: number;
    jwlr_B?: number;
    jwlr_R1?: number;
    jwlr_R2?: number;
    jwlr_omega?: number;
    jwlr_Cv?: number;
    jwlr_T0?: number;
    mixture_rule?: string;
    // Afterburn Kinetics (Aerobic Secondary Combustion)
    afterburn_enabled?: boolean;
    afterburn_energy?: number;
    afterburn_fuel_fraction?: number;
    afterburn_stoich_ratio?: number;
    afterburn_ignition_temp?: number;
    afterburn_tau_chem?: number;
    afterburn_c_mix?: number;
    afterburn_delay?: number;
    afterburn_c_edc?: number;
    afterburn_tau_expansion?: number;
    afterburn_ambient_o2_fraction?: number;
    ambient_o2_fraction?: number;
    afterburn_provenance?: 'real_calibrated' | 'zero_no_data' | 'zero_oxygen_balanced';
    // Provenance & Architectural Pillar Metadata
    provenance?: 'experimental' | 'hybrid' | 'default' | 'user';
    test_method?: string;
    solid_model?: string;
    burn_model?: string;
    product_model?: string;
    ideal_gamma?: number;
    ideal_R?: number;
    ideal_rho_0?: number;
    ideal_e_0?: number;
    rht_f_el_c?: number;
    cs_C?: number;
    cs_P?: number;
    dp_cohesion?: number;
    dp_friction_angle?: number;
    dp_dilatancy_angle?: number;
    dp_tensile_cutoff?: number;
    dp_hardening_modulus?: number;
    k0_earth_pressure?: number;
    cap_X0?: number;
    cap_W?: number;
    cap_D1?: number;
    cap_D2?: number;
    cap_R?: number;
    jh2_sigma_hel?: number;
    jh2_p_hel?: number;
    jh2_t_max?: number;
    jh2_A?: number;
    jh2_N?: number;
    jh2_B?: number;
    jh2_M?: number;
    jh2_C?: number;
    jh2_D1?: number;
    jh2_D2?: number;
    jh2_K1?: number;
    jh2_K2?: number;
    jh2_K3?: number;
    jh2_beta?: number;
    hb_sigma_ci?: number;
    hb_mi?: number;
    hb_gsi?: number;
    hb_D?: number;
    foam_plateau_stress?: number;
    foam_densification_strain?: number;
    foam_alpha?: number;
    foam_hardening?: number;
    sg_Y0?: number;
    sg_Ymax?: number;
    sg_beta?: number;
    sg_n?: number;
    sg_bp?: number;
    sg_bT?: number;
    reference: string;
    category: string;
}

export type SolverScope = 'MPM' | 'FEM' | 'FV' | 'MPM+FEM' | 'MPM+FV' | 'FEM+FV' | 'ALL';

export interface MPMMaterialParamInfo {
    key: string;
    label: string;
    shortDesc: string;
    unit?: string;
    section: 'model' | 'elasticity' | 'plasticity' | 'failure' | 'erosion' | 'johnson_cook' | 'mie_gruneisen' | 'davis_reactant' | 'davis_product' | 'crest_kinetics' | 'concrete_base' | 'rht' | 'kc' | 'cscm' | 'ideal_gas' | 'jwl' | 'programmed_burn' | 'lee_tarver' | 'hyperelastic' | 'cdp' | 'hill48' | 'afterburn' | 'tait_water' | 'cowper_symonds' | 'geomaterial' | 'geological_cap' | 'jh2_ceramic' | 'hoek_brown' | 'crushable_foam' | 'steinberg_guinan';
    solverScope?: SolverScope;
    tooltip: string;
}

export const MPM_MATERIAL_PARAM_INFO: Record<string, MPMMaterialParamInfo> = {
    'material_model': {
        key: 'material_model',
        label: 'Material Model',
        shortDesc: 'Constitutive formulation',
        section: 'model',
        solverScope: 'ALL',
        tooltip: 'Selects the constitutive formulation (Hypoelastic linear hardening vs Johnson-Cook + Mie-Grüneisen shock EOS).'
    },
    'preset': {
        key: 'preset',
        label: 'Material Preset',
        shortDesc: 'Pre-calibrated empirical parameters',
        section: 'model',
        solverScope: 'ALL',
        tooltip: 'Loads calibrated material parameters from published shock physics literature.'
    },
    'transfer_scheme': {
        key: 'transfer_scheme',
        label: 'MPM Transfer Scheme',
        shortDesc: 'Particle-grid interpolation kernel [MPM ONLY]',
        unit: 'dim',
        section: 'model',
        solverScope: 'MPM',
        tooltip: 'Selects particle-to-grid (P2G) and grid-to-particle (G2P) shape function kernel (Default/BSpline/Radial MLS/Cubic BSpline/GIMP/Standard).'
    },
    'density': {
        key: 'density',
        label: 'Density',
        shortDesc: 'Solid mass density (ρ₀)',
        unit: 'kg/m³',
        section: 'elasticity',
        solverScope: 'MPM+FEM',
        tooltip: 'Reference uncompressed solid mass density (rho_0) in kg/m³ for inertia, mass, and shock impedance.'
    },
    'youngs_modulus': {
        key: 'youngs_modulus',
        label: 'Young\'s Modulus (E)',
        shortDesc: 'Elastic tensile stiffness',
        unit: 'Pa',
        section: 'elasticity',
        solverScope: 'MPM+FEM',
        tooltip: 'Linear elastic tensile modulus E (Pa) - governs elastic stiffness before yielding.'
    },
    'poissons_ratio': {
        key: 'poissons_ratio',
        label: 'Poisson\'s Ratio (ν)',
        shortDesc: 'Lateral contraction ratio',
        unit: 'dim',
        section: 'elasticity',
        solverScope: 'MPM+FEM',
        tooltip: 'Poisson\'s ratio nu - ratio of transverse contraction to axial extension. Establishes shear modulus G.'
    },
    'yield_stress': {
        key: 'yield_stress',
        label: 'Yield Stress (σ_y0)',
        shortDesc: 'Static initial yield limit',
        unit: 'Pa',
        section: 'plasticity',
        solverScope: 'MPM+FEM',
        tooltip: 'Static initial yield stress (Pa) where reversible elastic strain ends and plastic flow begins.'
    },
    'hardening_modulus': {
        key: 'hardening_modulus',
        label: 'Hardening Modulus (H)',
        shortDesc: 'Linear plastic tangent slope',
        unit: 'Pa',
        section: 'plasticity',
        solverScope: 'MPM+FEM',
        tooltip: 'Linear plastic tangent slope H (Pa) for work hardening (Stress = Yield_Stress + H * ep).'
    },
    'friction_angle': {
        key: 'friction_angle',
        label: 'Internal Friction Angle (φ)',
        shortDesc: 'Drucker-Prager / Mohr-Coulomb friction',
        unit: 'deg',
        section: 'plasticity',
        solverScope: 'MPM+FEM',
        tooltip: 'Angle of internal friction φ (deg) setting pressure-dependent shear capacity: q_yield = c_dp + M_dp * p. Zero gives a pressure-independent (undrained / von Mises) yield.'
    },
    'cohesion': {
        key: 'cohesion',
        label: 'Cohesion (c)',
        shortDesc: 'Shear strength at zero confinement',
        unit: 'Pa',
        section: 'plasticity',
        solverScope: 'MPM+FEM',
        tooltip: 'Cohesion c (Pa): shear strength at zero normal stress. For rocks and concretes c = UCS * (1 - sin φ) / (2 cos φ); for undrained clays c = Cu.'
    },
    'dilation_angle': {
        key: 'dilation_angle',
        label: 'Dilatancy Angle (ψ)',
        shortDesc: 'Plastic volumetric expansion rate',
        unit: 'deg',
        section: 'plasticity',
        solverScope: 'MPM+FEM',
        tooltip: 'Dilatancy angle ψ (deg) governing plastic volume expansion during shear; ψ < φ gives non-associated flow (dense sand, rock, concrete).'
    },
    'tensile_cutoff': {
        key: 'tensile_cutoff',
        label: 'Tensile Cutoff',
        shortDesc: 'Hydrostatic tension limit',
        unit: 'Pa',
        section: 'plasticity',
        solverScope: 'MPM+FEM',
        tooltip: 'Maximum sustainable hydrostatic tension (Pa) before the Drucker-Prager cone is truncated.'
    },
    'failure_strain': {
        key: 'failure_strain',
        label: 'Failure Strain (ε_f)',
        shortDesc: 'Plastic fracture threshold',
        unit: 'dim',
        section: 'failure',
        solverScope: 'MPM+FEM',
        tooltip: 'Equivalent plastic strain threshold ep_f where ductile fracture occurs and shear resistance is lost.'
    },
    'tensile_failure_stress': {
        key: 'tensile_failure_stress',
        label: 'Tensile Limit / Spall (σ_t)',
        shortDesc: 'Hydrodynamic spallation cutoff',
        unit: 'Pa',
        section: 'failure',
        solverScope: 'MPM+FEM',
        tooltip: 'Maximum allowable hydrostatic tensile stress (Pa) before cavitation / spall rupture occurs.'
    },
    'directional_crack_band': {
        key: 'directional_crack_band',
        label: 'Directional Crack Band',
        shortDesc: 'Bažant crack angle projection',
        section: 'failure',
        solverScope: 'MPM+FEM',
        tooltip: 'Scales fracture energy based on principal tensile stress angle, eliminating energy penalty on diagonal cracks.'
    },
    'nonlocal_radius': {
        key: 'nonlocal_radius',
        label: 'Non-Local Damage Radius (Rc)',
        shortDesc: 'Fracture process zone width',
        unit: 'm',
        section: 'failure',
        solverScope: 'MPM+FEM',
        tooltip: 'Averages damage across elements within physical radius Rc (e.g. 0.05m = 50mm for concrete aggregate, 0.0m for steel).'
    },
    'weibull_modulus': {
        key: 'weibull_modulus',
        label: 'Weibull Modulus (m_w)',
        shortDesc: 'Microstructural flaw shape factor (22-35 wrought metals, 15-20 carbide/cast, 6-12 ceramics/concrete)',
        unit: 'dim',
        section: 'failure',
        solverScope: 'MPM+FEM',
        tooltip: 'Dimensionless Weibull shape parameter m_w governing fracture/flaw variability across particles and elements (22-35 for wrought steels/alloys, 15-20 for high-hardness carbide steels, 6-12 for ceramics/concrete/rock).'
    },
    'weibull_scale': {
        key: 'weibull_scale',
        label: 'Weibull Scale (η_w)',
        shortDesc: 'Mean flaw strength scale factor',
        unit: 'dim',
        section: 'failure',
        solverScope: 'MPM+FEM',
        tooltip: 'Dimensionless Weibull scale parameter adjusting the mean fracture/strength multiplier (E[w] = eta_w when V_ref = 0).'
    },
    'weibull_ref_volume': {
        key: 'weibull_ref_volume',
        label: 'Weibull Reference Volume (V_ref)',
        shortDesc: '0 = scale-free RVE ductile homogenization; > 0 = Griffith volume scaling (V_ref / V_link)^(1/m_w)',
        unit: 'm³',
        section: 'failure',
        solverScope: 'MPM+FEM',
        tooltip: 'Set to 0.0 (default for ductile metals/soils/foams) for scale-free unit-mean microstructural scatter with RVE homogenization on coarse meshes. Set > 0.0 (m³) for brittle ceramics (1e-6 m³), concrete (1e-3 m³), or rock (1e-4 m³) for mesh-regularized Griffith weakest-link size scaling.'
    },
    'weibull_corr_length': {
        key: 'weibull_corr_length',
        label: 'Weibull Correlation Length (l_corr)',
        shortDesc: 'Physical microstructural correlation scale (mesh-independent)',
        unit: 'm',
        section: 'failure',
        solverScope: 'MPM+FEM',
        tooltip: 'Physical spatial correlation length of microstructural flaw clusters (e.g. 0.002 m = 2 mm for rolled armor steel, 0.030 m = 30 mm for concrete aggregate, 0.0015 m = 1.5 mm for ceramics), guaranteeing mesh-independent random fields under dx refinement.'
    },
    'weibull_seed': {
        key: 'weibull_seed',
        label: 'Weibull Random Seed',
        shortDesc: 'Deterministic PRNG realization seed',
        unit: 'dim',
        section: 'failure',
        solverScope: 'MPM+FEM',
        tooltip: 'Integer realization seed for deterministic, reproducible spatial Weibull flaw fields across CPU and GPU runs (change seed for Monte Carlo V50 ensembles).'
    },
    'enable_strain_erosion': {
        key: 'enable_strain_erosion',
        label: 'Enable Strain Erosion',
        shortDesc: 'Delete element / erode particle upon strain threshold',
        section: 'erosion',
        solverScope: 'MPM+FEM',
        tooltip: 'Erode (delete) FEM elements or MPM particles when equivalent plastic strain exceeds threshold.'
    },
    'erosion_strain': {
        key: 'erosion_strain',
        label: 'Erosion Strain (ε_ero)',
        shortDesc: 'Plastic strain erosion cutoff',
        unit: 'dim',
        section: 'erosion',
        solverScope: 'MPM+FEM',
        tooltip: 'Equivalent plastic strain threshold ep_bar at or above which the element/particle is deleted.'
    },
    'enable_stress_erosion': {
        key: 'enable_stress_erosion',
        label: 'Enable Stress Erosion',
        shortDesc: 'Delete element / particle under tensile rupture',
        section: 'erosion',
        solverScope: 'MPM+FEM',
        tooltip: 'Erode (delete) FEM elements or MPM particles when hydrostatic tensile stress exceeds threshold.'
    },
    'erosion_stress': {
        key: 'erosion_stress',
        label: 'Erosion Tensile Stress (σ_ero)',
        shortDesc: 'Tensile stress erosion cutoff',
        unit: 'Pa',
        section: 'erosion',
        solverScope: 'MPM+FEM',
        tooltip: 'Maximum allowable hydrostatic mean tensile stress (Pa) before element/particle is eroded and deleted.'
    },
    'enable_timestep_erosion': {
        key: 'enable_timestep_erosion',
        label: 'Enable Timestep Erosion [FEM ONLY]',
        shortDesc: 'Delete distorted hex elements choking dt',
        section: 'erosion',
        solverScope: 'FEM',
        tooltip: 'Erode highly deformed FEM elements whose stable Courant time step drops below the fraction threshold of initial time step.'
    },
    'timestep_erosion_factor': {
        key: 'timestep_erosion_factor',
        label: 'Timestep Erosion Factor (η) [FEM ONLY]',
        shortDesc: 'Courant step erosion ratio dt/dt0',
        unit: 'dim',
        section: 'erosion',
        solverScope: 'FEM',
        tooltip: 'Fraction of initial element time step dt0 below which severe distortion triggers element erosion (default 0.10).'
    },
    'jc_A': {
        key: 'jc_A',
        label: 'JC A: Base Yield Stress',
        shortDesc: 'Quasi-static yield strength (A)',
        unit: 'Pa',
        section: 'johnson_cook',
        solverScope: 'MPM+FEM',
        tooltip: 'Johnson-Cook base yield strength A (Pa) at reference strain rate and room temperature.'
    },
    'jc_B': {
        key: 'jc_B',
        label: 'JC B: Hardening Modulus',
        shortDesc: 'Strain hardening coefficient (B)',
        unit: 'Pa',
        section: 'johnson_cook',
        solverScope: 'MPM+FEM',
        tooltip: 'Johnson-Cook strain hardening coefficient B (Pa) in the flow stress term (A + B * ep^n).'
    },
    'jc_n': {
        key: 'jc_n',
        label: 'JC n: Hardening Exponent',
        shortDesc: 'Power-law hardening curvature (n)',
        unit: 'dim',
        section: 'johnson_cook',
        solverScope: 'MPM+FEM',
        tooltip: 'Johnson-Cook work-hardening exponent n (parabolic hardening when n < 1).'
    },
    'jc_C': {
        key: 'jc_C',
        label: 'JC C: Strain Rate Coeff',
        shortDesc: 'Dynamic rate sensitivity (C)',
        unit: 'dim',
        section: 'johnson_cook',
        solverScope: 'MPM+FEM',
        tooltip: 'Johnson-Cook strain rate sensitivity coefficient C - dynamic strengthening under blast rates.'
    },
    'jc_m': {
        key: 'jc_m',
        label: 'JC m: Thermal Softening',
        shortDesc: 'Softening rate as T → T_melt (m)',
        unit: 'dim',
        section: 'johnson_cook',
        solverScope: 'MPM+FEM',
        tooltip: 'Johnson-Cook thermal softening exponent m - governs flow stress drop as temperature rises.'
    },
    'T_melt': {
        key: 'T_melt',
        label: 'T Melt: Melting Point',
        shortDesc: 'Zero shear strength temperature',
        unit: 'K',
        section: 'johnson_cook',
        solverScope: 'MPM+FEM',
        tooltip: 'Melting temperature T_melt (K) - yield stress drops to 0 at or above this temperature.'
    },
    'T_room': {
        key: 'T_room',
        label: 'T Room: Reference Temp',
        shortDesc: 'Ambient temperature baseline',
        unit: 'K',
        section: 'johnson_cook',
        solverScope: 'MPM+FEM',
        tooltip: 'Reference ambient temperature T_room (K) used to calculate homologous temperature T*.'
    },
    'Cp': {
        key: 'Cp',
        label: 'Cp: Specific Heat',
        shortDesc: 'Plastic work to heat conversion',
        unit: 'J/(kg·K)',
        section: 'johnson_cook',
        solverScope: 'MPM+FEM',
        tooltip: 'Specific heat capacity Cp (J/kg·K) - converts 90% of plastic work into adiabatic heating.'
    },
    'mg_gamma0': {
        key: 'mg_gamma0',
        label: 'MG Γ₀: Grüneisen Coeff',
        shortDesc: 'Thermal pressure coupling (Γ₀)',
        unit: 'dim',
        section: 'mie_gruneisen',
        solverScope: 'MPM+FEM',
        tooltip: 'Grüneisen parameter Gamma_0 (dimensionless) - couples thermal internal energy to volumetric shock pressure.'
    },
    'mg_c0': {
        key: 'mg_c0',
        label: 'MG C₀: Bulk Sound Speed',
        shortDesc: 'Zero-pressure shock speed (C₀)',
        unit: 'm/s',
        section: 'mie_gruneisen',
        solverScope: 'MPM+FEM',
        tooltip: 'Bulk sound speed in uncompressed solid C_0 (m/s) in the shock Hugoniot equation (Us = C_0 + s * Up).'
    },
    'mg_s': {
        key: 'mg_s',
        label: 'MG s: Hugoniot Slope',
        shortDesc: 'Shock velocity vs particle velocity slope (s)',
        unit: 'dim',
        section: 'mie_gruneisen',
        solverScope: 'MPM+FEM',
        tooltip: 'Dimensionless slope s of the shock velocity vs. particle velocity Hugoniot curve (Us = C_0 + s * Up).'
    },
    // Concrete Core & Fracture Energy
    'fc': {
        key: 'fc',
        label: 'fc: Compressive Strength',
        shortDesc: 'Uniaxial compressive strength',
        unit: 'Pa',
        section: 'concrete_base',
        solverScope: 'MPM+FEM',
        tooltip: 'Uniaxial quasi-static compressive strength fc (Pa).'
    },
    'ft': {
        key: 'ft',
        label: 'ft: Tensile Strength',
        shortDesc: 'Direct tensile strength',
        unit: 'Pa',
        section: 'concrete_base',
        solverScope: 'MPM+FEM',
        tooltip: 'Direct tensile cracking strength ft (Pa).'
    },
    'G_f': {
        key: 'G_f',
        label: 'G_f: Fracture Energy',
        shortDesc: 'Tensile crack fracture energy',
        unit: 'N/m',
        section: 'concrete_base',
        solverScope: 'MPM+FEM',
        tooltip: 'Tensile fracture energy G_f (N/m) for mesh-objective crack regularization (Hillerborg model).'
    },
    'moisture_content': {
        key: 'moisture_content',
        label: 'Moisture Content',
        shortDesc: 'Water saturation mass fraction',
        unit: 'dim',
        section: 'concrete_base',
        solverScope: 'MPM+FEM',
        tooltip: 'Pore moisture saturation fraction S_w (0 = dry, 1 = fully saturated) for enhanced acoustic shock speed and pore stiffening.'
    },
    'dif_cap_compression': {
        key: 'dif_cap_compression',
        label: 'DIF Cap (Compression)',
        shortDesc: 'Max compressive rate factor',
        unit: 'dim',
        section: 'concrete_base',
        solverScope: 'MPM+FEM',
        tooltip: 'Maximum allowable Dynamic Increase Factor (DIF) under extreme strain rate compression.'
    },
    'dif_cap_tension': {
        key: 'dif_cap_tension',
        label: 'DIF Cap (Tension)',
        shortDesc: 'Max tensile rate factor',
        unit: 'dim',
        section: 'concrete_base',
        solverScope: 'MPM+FEM',
        tooltip: 'Maximum allowable Dynamic Increase Factor (DIF) under extreme strain rate tension.'
    },
    // RHT Model
    'rht_A': {
        key: 'rht_A',
        label: 'RHT A: Failure Surface Coeff',
        shortDesc: 'Failure surface multiplier',
        unit: 'dim',
        section: 'rht',
        solverScope: 'MPM+FEM',
        tooltip: 'RHT failure surface pre-factor A.'
    },
    'rht_N': {
        key: 'rht_N',
        label: 'RHT N: Pressure Exponent',
        shortDesc: 'Failure surface pressure exponent',
        unit: 'dim',
        section: 'rht',
        solverScope: 'MPM+FEM',
        tooltip: 'RHT failure surface pressure hardening exponent N.'
    },
    'rht_B': {
        key: 'rht_B',
        label: 'RHT B: Residual Surface Coeff',
        shortDesc: 'Residual shear multiplier',
        unit: 'dim',
        section: 'rht',
        solverScope: 'MPM+FEM',
        tooltip: 'RHT residual friction surface pre-factor B.'
    },
    'rht_M': {
        key: 'rht_M',
        label: 'RHT M: Residual Exponent',
        shortDesc: 'Residual friction exponent',
        unit: 'dim',
        section: 'rht',
        solverScope: 'MPM+FEM',
        tooltip: 'RHT residual friction pressure exponent M.'
    },
    'rht_Q0': {
        key: 'rht_Q0',
        label: 'RHT Q₀: Lode Ratio',
        shortDesc: 'Tensile/compressive meridian ratio',
        unit: 'dim',
        section: 'rht',
        solverScope: 'MPM+FEM',
        tooltip: 'RHT Lode meridian strength ratio Q0 at zero pressure.'
    },
    'rht_BQ': {
        key: 'rht_BQ',
        label: 'RHT B_Q: Lode Exponent',
        shortDesc: 'Lode angle pressure dependency',
        unit: 'dim',
        section: 'rht',
        solverScope: 'MPM+FEM',
        tooltip: 'RHT Lode angle dependence factor BQ.'
    },
    'rht_D1': {
        key: 'rht_D1',
        label: 'RHT D₁: Damage Strain Scaling',
        shortDesc: 'Compressive damage growth factor',
        unit: 'dim',
        section: 'rht',
        solverScope: 'MPM+FEM',
        tooltip: 'RHT damage accumulation parameter D1.'
    },
    'rht_D2': {
        key: 'rht_D2',
        label: 'RHT D₂: Damage Pressure Exponent',
        shortDesc: 'Damage pressure confinement factor',
        unit: 'dim',
        section: 'rht',
        solverScope: 'MPM+FEM',
        tooltip: 'RHT damage confinement exponent D2.'
    },
    'rht_p_crush': {
        key: 'rht_p_crush',
        label: 'RHT p_crush: Pore Crush',
        shortDesc: 'Porous compaction initiation',
        unit: 'Pa',
        section: 'rht',
        solverScope: 'MPM+FEM',
        tooltip: 'P-alpha EOS pore crush initiation pressure p_crush (Pa).'
    },
    'rht_p_lock': {
        key: 'rht_p_lock',
        label: 'RHT p_lock: Solid Compaction',
        shortDesc: 'Complete pore closure pressure',
        unit: 'Pa',
        section: 'rht',
        solverScope: 'MPM+FEM',
        tooltip: 'P-alpha EOS solid lock pressure p_lock (Pa) where porosity reaches 0.'
    },
    'rht_alpha0': {
        key: 'rht_alpha0',
        label: 'RHT α₀: Initial Porosity',
        shortDesc: 'Initial porous compaction ratio',
        unit: 'dim',
        section: 'rht',
        solverScope: 'MPM+FEM',
        tooltip: 'P-alpha EOS initial porous ratio alpha0 = rho_solid / rho_porous.'
    },
    'rht_n_comp': {
        key: 'rht_n_comp',
        label: 'RHT n_comp: Compaction Exponent',
        shortDesc: 'Porous compaction rate',
        unit: 'dim',
        section: 'rht',
        solverScope: 'MPM+FEM',
        tooltip: 'P-alpha compaction curvature exponent n_comp.'
    },
    'rht_betac': {
        key: 'rht_betac',
        label: 'RHT β_c: Compressive DIF Slope',
        shortDesc: 'DIF compressive rate sensitivity',
        unit: 'dim',
        section: 'rht',
        solverScope: 'MPM+FEM',
        tooltip: 'Compressive DIF strain rate sensitivity slope beta_c.'
    },
    'rht_deltat': {
        key: 'rht_deltat',
        label: 'RHT δ_t: Tensile DIF Slope',
        shortDesc: 'DIF tensile rate sensitivity',
        unit: 'dim',
        section: 'rht',
        solverScope: 'MPM+FEM',
        tooltip: 'Tensile DIF strain rate sensitivity slope delta_t.'
    },
    // K&C Model
    'kc_auto_generate': {
        key: 'kc_auto_generate',
        label: 'K&C Auto-Generate Parameters',
        shortDesc: 'Derive surfaces from fc and ft',
        section: 'kc',
        solverScope: 'MPM+FEM',
        tooltip: 'Automatically computes K&C (MAT_072R3) 3-surface failure envelopes from unconfined compressive strength fc.'
    },
    'kc_a0': {
        key: 'kc_a0',
        label: 'K&C a₀: Max Surface Cohesion',
        shortDesc: 'Maximum failure cohesion',
        unit: 'Pa',
        section: 'kc',
        solverScope: 'MPM+FEM',
        tooltip: 'K&C maximum yield surface cohesion a0 (Pa).'
    },
    'kc_a1': {
        key: 'kc_a1',
        label: 'K&C a₁: Max Surface Slope',
        shortDesc: 'Maximum friction slope',
        unit: 'dim',
        section: 'kc',
        solverScope: 'MPM+FEM',
        tooltip: 'K&C maximum yield surface pressure slope a1.'
    },
    'kc_a2': {
        key: 'kc_a2',
        label: 'K&C a₂: Max Surface Curvature',
        shortDesc: 'Maximum pressure curvature',
        unit: '1/Pa',
        section: 'kc',
        solverScope: 'MPM+FEM',
        tooltip: 'K&C maximum yield surface pressure curvature a2 (1/Pa).'
    },
    'kc_a0y': {
        key: 'kc_a0y',
        label: 'K&C a₀y: Initial Yield Cohesion',
        shortDesc: 'Initial elastic limit cohesion',
        unit: 'Pa',
        section: 'kc',
        solverScope: 'MPM+FEM',
        tooltip: 'K&C initial yield surface cohesion a0y (Pa).'
    },
    'kc_a1y': {
        key: 'kc_a1y',
        label: 'K&C a₁y: Initial Yield Slope',
        shortDesc: 'Initial elastic limit friction',
        unit: 'dim',
        section: 'kc',
        solverScope: 'MPM+FEM',
        tooltip: 'K&C initial yield surface pressure slope a1y.'
    },
    'kc_a2y': {
        key: 'kc_a2y',
        label: 'K&C a₂y: Initial Yield Curvature',
        shortDesc: 'Initial yield pressure curvature',
        unit: '1/Pa',
        section: 'kc',
        solverScope: 'MPM+FEM',
        tooltip: 'K&C initial yield surface pressure curvature a2y (1/Pa).'
    },
    'kc_a1r': {
        key: 'kc_a1r',
        label: 'K&C a₁r: Residual Friction',
        shortDesc: 'Residual friction slope',
        unit: 'dim',
        section: 'kc',
        solverScope: 'MPM+FEM',
        tooltip: 'K&C residual yield surface pressure slope a1r.'
    },
    'kc_a2r': {
        key: 'kc_a2r',
        label: 'K&C a₂r: Residual Curvature',
        shortDesc: 'Residual pressure curvature',
        unit: '1/Pa',
        section: 'kc',
        solverScope: 'MPM+FEM',
        tooltip: 'K&C residual yield surface pressure curvature a2r (1/Pa).'
    },
    'kc_b1': {
        key: 'kc_b1',
        label: 'K&C b₁: Damage Softening Rate',
        shortDesc: 'Post-peak softening parameter',
        unit: 'dim',
        section: 'kc',
        solverScope: 'MPM+FEM',
        tooltip: 'K&C post-peak damage softening evolution parameter b1.'
    },
    'kc_omega': {
        key: 'kc_omega',
        label: 'K&C ω: Dilatancy Factor',
        shortDesc: 'Fractional plastic dilatancy',
        unit: 'dim',
        section: 'kc',
        solverScope: 'MPM+FEM',
        tooltip: 'K&C fractional dilatancy parameter omega.'
    },
    // CSCM Model
    'cscm_alpha': {
        key: 'cscm_alpha',
        label: 'CSCM α: Triaxial Limit',
        shortDesc: 'Triaxial compression limit',
        unit: 'Pa',
        section: 'cscm',
        solverScope: 'MPM+FEM',
        tooltip: 'CSCM shear failure surface intercept alpha (Pa).'
    },
    'cscm_theta': {
        key: 'cscm_theta',
        label: 'CSCM θ: Friction Slope',
        shortDesc: 'High-pressure friction slope',
        unit: 'dim',
        section: 'cscm',
        solverScope: 'MPM+FEM',
        tooltip: 'CSCM linear friction angle parameter theta.'
    },
    'cscm_lambda': {
        key: 'cscm_lambda',
        label: 'CSCM λ: Curvature Strength',
        shortDesc: 'Nonlinear curvature multiplier',
        unit: 'Pa',
        section: 'cscm',
        solverScope: 'MPM+FEM',
        tooltip: 'CSCM nonlinear shear envelope parameter lambda (Pa).'
    },
    'cscm_beta': {
        key: 'cscm_beta',
        label: 'CSCM β: Curvature Exponent',
        shortDesc: 'Pressure curvature decay',
        unit: '1/Pa',
        section: 'cscm',
        solverScope: 'MPM+FEM',
        tooltip: 'CSCM exponential curvature decay beta (1/Pa).'
    },
    'cscm_R': {
        key: 'cscm_R',
        label: 'CSCM R: Cap Aspect Ratio',
        shortDesc: 'Elliptical hardening cap ratio',
        unit: 'dim',
        section: 'cscm',
        solverScope: 'MPM+FEM',
        tooltip: 'CSCM elliptical cap aspect ratio R.'
    },
    'cscm_X0': {
        key: 'cscm_X0',
        label: 'CSCM X₀: Initial Cap Position',
        shortDesc: 'Pore crush cap threshold',
        unit: 'Pa',
        section: 'cscm',
        solverScope: 'MPM+FEM',
        tooltip: 'CSCM initial cap yield position X0 (Pa).'
    },
    'cscm_W': {
        key: 'cscm_W',
        label: 'CSCM W: Max Plastic Compaction',
        shortDesc: 'Maximum plastic volumetric strain',
        unit: 'dim',
        section: 'cscm',
        solverScope: 'MPM+FEM',
        tooltip: 'CSCM maximum plastic volume compaction strain W.'
    },
    'cscm_D1': {
        key: 'cscm_D1',
        label: 'CSCM D₁: Brittle Damage Constant',
        shortDesc: 'Tensile brittle damage growth',
        unit: '1/Pa',
        section: 'cscm',
        solverScope: 'MPM+FEM',
        tooltip: 'CSCM brittle damage growth parameter D1 (1/Pa).'
    },
    'cscm_D2': {
        key: 'cscm_D2',
        label: 'CSCM D₂: Ductile Damage Constant',
        shortDesc: 'Shear ductile damage growth',
        unit: 'dim',
        section: 'cscm',
        solverScope: 'MPM+FEM',
        tooltip: 'CSCM ductile damage accumulation parameter D2.'
    },
    // Davis Solid Reactant
    'davis_c0': {
        key: 'davis_c0',
        label: 'Davis C₀: Reactant Sound Speed',
        shortDesc: 'Solid HE bulk sound speed',
        unit: 'm/s',
        section: 'davis_reactant',
        solverScope: 'MPM+FV',
        tooltip: 'Unreacted solid high-explosive bulk acoustic sound speed c0 (m/s).'
    },
    'davis_s1': {
        key: 'davis_s1',
        label: 'Davis s₁: Reactant Hugoniot Slope',
        shortDesc: 'Us-Up linear slope for reactant',
        unit: 'dim',
        section: 'davis_reactant',
        solverScope: 'MPM+FV',
        tooltip: 'Hugoniot linear shock-particle velocity slope s1 for the unreacted solid phase.'
    },
    'davis_gamma0': {
        key: 'davis_gamma0',
        label: 'Davis Γ₀: Reactant Grüneisen',
        shortDesc: 'Solid thermal pressure coupling',
        unit: 'dim',
        section: 'davis_reactant',
        solverScope: 'MPM+FV',
        tooltip: 'Reference Grüneisen ratio gamma0 for unreacted solid explosive.'
    },
    'davis_cv': {
        key: 'davis_cv',
        label: 'Davis Cv: Specific Heat',
        shortDesc: 'Solid specific heat capacity',
        unit: 'J/(kg·K)',
        section: 'davis_reactant',
        solverScope: 'MPM+FV',
        tooltip: 'Specific heat capacity at constant volume for unreacted solid HE (J/(kg·K)).'
    },
    'davis_t0': {
        key: 'davis_t0',
        label: 'Davis T₀: Reference Temp',
        shortDesc: 'Solid initial temperature',
        unit: 'K',
        section: 'davis_reactant',
        solverScope: 'MPM+FV',
        tooltip: 'Reference ambient initial temperature T0 (K) for unreacted explosive.'
    },
    'davis_rho0': {
        key: 'davis_rho0',
        label: 'Davis ρ₀: Solid Density',
        shortDesc: 'Unreacted reference density',
        unit: 'kg/m³',
        section: 'davis_reactant',
        solverScope: 'MPM+FV',
        tooltip: 'Reference solid explosive mass density rho0 (kg/m³).'
    },
    // Davis Product Gas
    'davis_a': {
        key: 'davis_a',
        label: 'Davis a: Dense Gas Exponent',
        shortDesc: 'High-density isentrope exponent',
        unit: 'dim',
        section: 'davis_product',
        solverScope: 'MPM+FV',
        tooltip: 'High-density non-ideal gas isentrope exponent parameter (a).'
    },
    'davis_b': {
        key: 'davis_b',
        label: 'Davis b: Curvature Exponent',
        shortDesc: 'Transition curvature exponent',
        unit: 'dim',
        section: 'davis_product',
        solverScope: 'MPM+FV',
        tooltip: 'Transition curvature exponent parameter (b) connecting dense fluid to ideal gas.'
    },
    'davis_k': {
        key: 'davis_k',
        label: 'Davis k: Dilute Adiabatic Exponent',
        shortDesc: 'Low-density adiabatic exponent (k)',
        unit: 'dim',
        section: 'davis_product',
        solverScope: 'MPM+FV',
        tooltip: 'Low-density asymptotic adiabatic gas exponent (k = Cp/Cv ≈ 1.30–1.40).'
    },
    'davis_vc': {
        key: 'davis_vc',
        label: 'Davis Vc: Transition Volume',
        shortDesc: 'Characteristic transition relative volume',
        unit: 'dim',
        section: 'davis_product',
        solverScope: 'MPM+FV',
        tooltip: 'Characteristic relative volume Vc marking the transition between dense and expanded product states.'
    },
    'davis_pc': {
        key: 'davis_pc',
        label: 'Davis Pc: Transition Pressure',
        shortDesc: 'Characteristic transition pressure',
        unit: 'Pa',
        section: 'davis_product',
        solverScope: 'MPM+FV',
        tooltip: 'Characteristic transition pressure Pc (Pa) at volume Vc.'
    },
    'davis_q_det': {
        key: 'davis_q_det',
        label: 'Davis Q: Detonation Energy',
        shortDesc: 'Specific chemical heat of reaction',
        unit: 'J/kg',
        section: 'davis_product',
        solverScope: 'MPM+FV',
        tooltip: 'Specific chemical detonation energy release Q (J/kg) converted into product enthalpy.'
    },
    // CREST Reaction Kinetics
    'crest_b1': {
        key: 'crest_b1',
        label: 'CREST b₁: Ignition Rate Coeff',
        shortDesc: 'Hot-spot ignition rate constant',
        unit: '1/s',
        section: 'crest_kinetics',
        solverScope: 'MPM+FV',
        tooltip: 'CREST hot-spot ignition rate multiplier b1 (1/s).'
    },
    'crest_c1': {
        key: 'crest_c1',
        label: 'CREST c₁: Ignition Unreacted Power',
        shortDesc: 'Ignition reactant fraction exponent',
        unit: 'dim',
        section: 'crest_kinetics',
        solverScope: 'MPM+FV',
        tooltip: 'Exponent c1 on the unreacted solid fraction (1 - λ) in the ignition channel.'
    },
    'crest_m1': {
        key: 'crest_m1',
        label: 'CREST m₁: Ignition Entropy Power',
        shortDesc: 'Ignition shock entropy exponent',
        unit: 'dim',
        section: 'crest_kinetics',
        solverScope: 'MPM+FV',
        tooltip: 'Entropy sensitivity exponent m1 for the hot-spot ignition channel.'
    },
    'crest_b2': {
        key: 'crest_b2',
        label: 'CREST b₂: Growth Rate Coeff',
        shortDesc: 'Main grain-burning rate constant',
        unit: '1/s',
        section: 'crest_kinetics',
        solverScope: 'MPM+FV',
        tooltip: 'CREST grain-growth burning rate multiplier b2 (1/s).'
    },
    'crest_c2': {
        key: 'crest_c2',
        label: 'CREST c₂: Growth Reacted Power',
        shortDesc: 'Grain-growth product fraction exponent',
        unit: 'dim',
        section: 'crest_kinetics',
        solverScope: 'MPM+FV',
        tooltip: 'Exponent c2 on the reacted fraction (λ) representing growing flame surface area.'
    },
    'crest_c3': {
        key: 'crest_c3',
        label: 'CREST c₃: Growth Unreacted Power',
        shortDesc: 'Grain-growth reactant fraction exponent',
        unit: 'dim',
        section: 'crest_kinetics',
        solverScope: 'MPM+FV',
        tooltip: 'Exponent c3 on the unreacted fraction (1 - λ) in the growth channel.'
    },
    'crest_m2': {
        key: 'crest_m2',
        label: 'CREST m₂: Growth Entropy Power',
        shortDesc: 'Grain-growth shock entropy exponent',
        unit: 'dim',
        section: 'crest_kinetics',
        solverScope: 'MPM+FV',
        tooltip: 'Entropy sensitivity exponent m2 for the grain-growth channel.'
    },
    'crest_s0': {
        key: 'crest_s0',
        label: 'CREST s₀: Entropy Scale',
        shortDesc: 'Reference normalization entropy',
        unit: 'J/(kg·K)',
        section: 'crest_kinetics',
        solverScope: 'MPM+FV',
        tooltip: 'Reference shock entropy scale s0 (J/(kg·K)) used to non-dimensionalize effective shock entropy.'
    },
    'crest_s_threshold': {
        key: 'crest_s_threshold',
        label: 'CREST s_th: Ignition Threshold',
        shortDesc: 'Minimum shock entropy to ignite',
        unit: 'J/(kg·K)',
        section: 'crest_kinetics',
        solverScope: 'MPM+FV',
        tooltip: 'Minimum shock entropy threshold below which no ignition or reaction progress occurs.'
    },
    'crest_awe_K0s': {
        key: 'crest_awe_K0s',
        label: 'AWE CREST K₀s: Solid Bulk Modulus',
        shortDesc: 'Reactant bulk modulus at TMD',
        unit: 'Pa',
        section: 'crest_kinetics',
        solverScope: 'MPM+FEM',
        tooltip: "Zero-pressure bulk modulus of the solid reactant in the AWE finite-strain principal isentrope: pi(f) = 3·K0s·f·(2f+1)^(5/2)·(F + f·F'/2), with f = ½((ρs/ρ0s)^(2/3) − 1) and F = exp(gA+gB+gC). Source: Handley (2006) Table 2; Cartwright (2016) Table 3.1."
    },
    'crest_awe_A1': {
        key: 'crest_awe_A1',
        label: 'AWE CREST A₁: Isentrope Coefficient 1',
        shortDesc: 'Low-strain polynomial coefficient',
        unit: 'dim',
        section: 'crest_kinetics',
        solverScope: 'MPM+FEM',
        tooltip: 'Linear coefficient of gA(f) = A1·f + A2·f² + A3·f³ in the exponent of the isentrope correction F(f). Fitted to Hugoniot/isentrope data.'
    },
    'crest_awe_A2': {
        key: 'crest_awe_A2',
        label: 'AWE CREST A₂: Isentrope Coefficient 2',
        shortDesc: 'Quadratic polynomial coefficient',
        unit: 'dim',
        section: 'crest_kinetics',
        solverScope: 'MPM+FEM',
        tooltip: 'Quadratic coefficient of gA(f); controls stiffening of the unreacted isentrope with compression.'
    },
    'crest_awe_A3': {
        key: 'crest_awe_A3',
        label: 'AWE CREST A₃: Isentrope Coefficient 3',
        shortDesc: 'Cubic polynomial coefficient',
        unit: 'dim',
        section: 'crest_kinetics',
        solverScope: 'MPM+FEM',
        tooltip: 'Cubic coefficient of gA(f). Zero for both published sets (EDC37, PBX 9502).'
    },
    'crest_awe_B1': {
        key: 'crest_awe_B1',
        label: 'AWE CREST B₁: High-Strain Coefficient 1',
        shortDesc: 'High-strain branch linear term',
        unit: 'dim',
        section: 'crest_kinetics',
        solverScope: 'MPM+FEM',
        tooltip: 'Linear coefficient of the arctan-smoothed high-strain polynomial B1·(f−fc) + B2·(f−fc)² + B3·(f−fc)³ applied above branch strain fc. Zero disables the branch (EDC37).'
    },
    'crest_awe_B2': {
        key: 'crest_awe_B2',
        label: 'AWE CREST B₂: High-Strain Coefficient 2',
        shortDesc: 'High-strain branch quadratic term',
        unit: 'dim',
        section: 'crest_kinetics',
        solverScope: 'MPM+FEM',
        tooltip: 'Quadratic coefficient of the high-strain polynomial added to the isentrope exponent above fc.'
    },
    'crest_awe_B3': {
        key: 'crest_awe_B3',
        label: 'AWE CREST B₃: High-Strain Coefficient 3',
        shortDesc: 'High-strain branch cubic term',
        unit: 'dim',
        section: 'crest_kinetics',
        solverScope: 'MPM+FEM',
        tooltip: 'Cubic coefficient of the high-strain polynomial. Zero for both published sets.'
    },
    'crest_awe_fc': {
        key: 'crest_awe_fc',
        label: 'AWE CREST fc: Branch Strain',
        shortDesc: 'Strain where high-strain branch switches on',
        unit: 'dim',
        section: 'crest_kinetics',
        solverScope: 'MPM+FEM',
        tooltip: 'Finite strain f at which the high-strain polynomial branch is centred; used with δ in the smooth switch 0.5·(1 − (2/π)·atan((f−fc)/δ)).'
    },
    'crest_awe_delta': {
        key: 'crest_awe_delta',
        label: 'AWE CREST δ: Branch Smoothing Width',
        shortDesc: 'Arctan switch width',
        unit: 'dim',
        section: 'crest_kinetics',
        solverScope: 'MPM+FEM',
        tooltip: 'Smoothing width of the branch switch. Must be > 0 for the B-polynomial to be active; zero disables the branch.'
    },
    'crest_awe_Gamma1': {
        key: 'crest_awe_Gamma1',
        label: 'AWE CREST Γ₁: Grüneisen Amplitude',
        shortDesc: 'Strain-dependent Grüneisen coefficient',
        unit: 'dim',
        section: 'crest_kinetics',
        solverScope: 'MPM+FEM',
        tooltip: 'Γ(x) = γ00 + Γ1·x^m·exp(−Γ2·x), x = ρ0s/ρs. Sets the thermal-pressure response of the solid reactant.'
    },
    'crest_awe_Gamma2': {
        key: 'crest_awe_Gamma2',
        label: 'AWE CREST Γ₂: Grüneisen Decay',
        shortDesc: 'Grüneisen exponential decay rate',
        unit: 'dim',
        section: 'crest_kinetics',
        solverScope: 'MPM+FEM',
        tooltip: 'Exponential decay rate in Γ(x); also enters τ = exp(−∫Γ/x dx), the integrating factor that defines shock entropy Zs.'
    },
    'crest_awe_gamma00': {
        key: 'crest_awe_gamma00',
        label: 'AWE CREST γ00: Grüneisen Floor',
        shortDesc: 'High-compression Grüneisen limit',
        unit: 'dim',
        section: 'crest_kinetics',
        solverScope: 'MPM+FEM',
        tooltip: 'Asymptotic Grüneisen parameter at strong compression (published value 0.4).'
    },
    'crest_awe_m': {
        key: 'crest_awe_m',
        label: 'AWE CREST m: Grüneisen Exponent',
        shortDesc: 'Power on x in Γ(x)',
        unit: 'dim',
        section: 'crest_kinetics',
        solverScope: 'MPM+FEM',
        tooltip: 'Exponent m in Γ(x) = γ00 + Γ1·x^m·exp(−Γ2·x). Published value 2.'
    },
    'crest_awe_c0': {
        key: 'crest_awe_c0',
        label: 'AWE CREST c0: Fast Rate Coefficient',
        shortDesc: 'Fast-channel rate prefactor; > 0 activates AWE CREST',
        unit: 'μs⁻²·(Mbar·cm³/g)^−c1',
        section: 'crest_kinetics',
        solverScope: 'MPM+FEM',
        tooltip: 'Fast rate b1 = min(4000, c0·Zs^c1) in μs⁻². A value > 0 switches the solver from the legacy CREST model to the AWE finite-strain CREST model; 0 keeps the legacy model. Source: Handley (2006) Table 2; Cartwright (2016) Table 3.1.'
    },
    'crest_awe_c1': {
        key: 'crest_awe_c1',
        label: 'AWE CREST c1: Fast Rate Exponent',
        shortDesc: 'Shock-entropy exponent of fast rate',
        unit: 'dim',
        section: 'crest_kinetics',
        solverScope: 'MPM+FEM',
        tooltip: 'Exponent on Zs in b1 = c0·Zs^c1.'
    },
    'crest_awe_c2': {
        key: 'crest_awe_c2',
        label: 'AWE CREST c2: Slow Rate Coefficient',
        shortDesc: 'Slow-channel rate prefactor',
        unit: 'μs⁻²·(Mbar·cm³/g)^−c3',
        section: 'crest_kinetics',
        solverScope: 'MPM+FEM',
        tooltip: 'Slow rate b2 = min(4000, c2·Zs^c3) in μs⁻².'
    },
    'crest_awe_c3': {
        key: 'crest_awe_c3',
        label: 'AWE CREST c3: Slow Rate Exponent',
        shortDesc: 'Shock-entropy exponent of slow rate',
        unit: 'dim',
        section: 'crest_kinetics',
        solverScope: 'MPM+FEM',
        tooltip: 'Exponent on Zs in b2 = c2·Zs^c3.'
    },
    'crest_awe_c6': {
        key: 'crest_awe_c6',
        label: 'AWE CREST c6: Fast Weight Coefficient',
        shortDesc: 'Fast-channel burn weight prefactor',
        unit: 'μs⁻¹·(Mbar·cm³/g)^−c12',
        section: 'crest_kinetics',
        solverScope: 'MPM+FEM',
        tooltip: 'Fast weight M1 = c6·Zs^c12/√b1. Zero disables the fast channel (EDC37).'
    },
    'crest_awe_c8': {
        key: 'crest_awe_c8',
        label: 'AWE CREST c8: Slow Low-Zs Coefficient',
        shortDesc: 'Low-entropy slow weight term',
        unit: 'μs⁻¹·(Mbar·cm³/g)^c9',
        section: 'crest_kinetics',
        solverScope: 'MPM+FEM',
        tooltip: 'Contributes c8·Zs^(−c9) to the slow-channel numerator in M2 = min(10, (c8·Zs^−c9 + c10·(Zs−c13)^c11)/√b2).'
    },
    'crest_awe_c9': {
        key: 'crest_awe_c9',
        label: 'AWE CREST c9: Slow Low-Zs Exponent',
        shortDesc: 'Exponent of the low-entropy term',
        unit: 'dim',
        section: 'crest_kinetics',
        solverScope: 'MPM+FEM',
        tooltip: 'Exponent in the c8 term.'
    },
    'crest_awe_c10': {
        key: 'crest_awe_c10',
        label: 'AWE CREST c10: Slow High-Zs Coefficient',
        shortDesc: 'High-entropy slow weight term',
        unit: 'μs⁻¹·(Mbar·cm³/g)^−c11',
        section: 'crest_kinetics',
        solverScope: 'MPM+FEM',
        tooltip: 'Coefficient of c10·(Zs − c13)^c11 in the slow-channel numerator, active for Zs > c13.'
    },
    'crest_awe_c11': {
        key: 'crest_awe_c11',
        label: 'AWE CREST c11: Slow High-Zs Exponent',
        shortDesc: 'Exponent of the high-entropy term',
        unit: 'dim',
        section: 'crest_kinetics',
        solverScope: 'MPM+FEM',
        tooltip: 'Exponent in the c10 term.'
    },
    'crest_awe_c12': {
        key: 'crest_awe_c12',
        label: 'AWE CREST c12: Fast Weight Exponent',
        shortDesc: 'Shock-entropy exponent of fast weight',
        unit: 'dim',
        section: 'crest_kinetics',
        solverScope: 'MPM+FEM',
        tooltip: 'Exponent on Zs in M1 = c6·Zs^c12/√b1.'
    },
    'crest_awe_c13': {
        key: 'crest_awe_c13',
        label: 'AWE CREST c13: Entropy Threshold',
        shortDesc: 'Shock entropy below which the c10 term is off',
        unit: 'Mbar·cm³/g',
        section: 'crest_kinetics',
        solverScope: 'MPM+FEM',
        tooltip: 'Threshold shock entropy for the high-entropy slow channel; also seeds detonator-initiated Zs (2·c13, minimum 0.02).'
    },
    // Ideal Gas CFD
    'atm_pressure': {
        key: 'atm_pressure',
        label: 'Ambient Pressure',
        shortDesc: 'Background static pressure',
        unit: 'Pa',
        section: 'ideal_gas',
        solverScope: 'FV',
        tooltip: 'Background atmospheric/fluid static pressure (Pa).'
    },
    'atm_temperature': {
        key: 'atm_temperature',
        label: 'Ambient Temperature',
        shortDesc: 'Background static temperature',
        unit: 'K',
        section: 'ideal_gas',
        solverScope: 'FV',
        tooltip: 'Background ambient temperature (K).'
    },
    'gamma': {
        key: 'gamma',
        label: 'Specific Heat Ratio (γ)',
        shortDesc: 'Ratio of specific heats Cp/Cv',
        unit: 'dim',
        section: 'ideal_gas',
        solverScope: 'FV',
        tooltip: 'Specific heat ratio gamma = Cp / Cv (1.40 for diatomic air, 1.667 for noble gases).'
    },
    // JWL CFD
    'composition': {
        key: 'composition',
        label: 'Explosive Composition',
        shortDesc: 'Chemical composition name',
        section: 'jwl',
        solverScope: 'FV',
        tooltip: 'High explosive chemical formulation identifier.'
    },
    'rho': {
        key: 'rho',
        label: 'Solid Density (ρ)',
        shortDesc: 'Unreacted solid density',
        unit: 'kg/m³',
        section: 'jwl',
        solverScope: 'FV',
        tooltip: 'Unreacted solid explosive density (kg/m³).'
    },
    'detonation_energy': {
        key: 'detonation_energy',
        label: 'Detonation Energy (E₀)',
        shortDesc: 'Specific chemical energy release',
        unit: 'J/kg',
        section: 'jwl',
        solverScope: 'FV',
        tooltip: 'Volumetric chemical detonation energy release E0 (J/kg).'
    },
    'det_vel': {
        key: 'det_vel',
        label: 'Detonation Velocity (D)',
        shortDesc: 'Chapman-Jouguet detonation wave speed',
        unit: 'm/s',
        section: 'jwl',
        solverScope: 'FV',
        tooltip: 'Chapman-Jouguet steady detonation wave speed D (m/s).'
    },
    'jwl_A': {
        key: 'jwl_A',
        label: 'JWL A: High-Pressure Coeff',
        shortDesc: 'JWL high-pressure expansion term',
        unit: 'Pa',
        section: 'jwl',
        solverScope: 'FV',
        tooltip: 'JWL high-pressure expansion coefficient A (Pa).'
    },
    'jwl_B': {
        key: 'jwl_B',
        label: 'JWL B: Mid-Pressure Coeff',
        shortDesc: 'JWL mid-pressure expansion term',
        unit: 'Pa',
        section: 'jwl',
        solverScope: 'FV',
        tooltip: 'JWL mid-pressure expansion coefficient B (Pa).'
    },
    'jwl_R1': {
        key: 'jwl_R1',
        label: 'JWL R₁: High-Pressure Decay',
        shortDesc: 'JWL exponential decay rate 1',
        unit: 'dim',
        section: 'jwl',
        solverScope: 'FV',
        tooltip: 'Non-dimensional high-pressure exponential decay rate R1.'
    },
    'jwl_R2': {
        key: 'jwl_R2',
        label: 'JWL R₂: Mid-Pressure Decay',
        shortDesc: 'JWL exponential decay rate 2',
        unit: 'dim',
        section: 'jwl',
        solverScope: 'FV',
        tooltip: 'Non-dimensional mid-pressure exponential decay rate R2.'
    },
    'jwl_omega': {
        key: 'jwl_omega',
        label: 'JWL ω: Grüneisen Parameter',
        shortDesc: 'JWL fractional Grüneisen ratio',
        unit: 'dim',
        section: 'jwl',
        solverScope: 'FV',
        tooltip: 'Fractional Grüneisen ratio omega = Cp/Cv - 1 for product gas.'
    },
    // Afterburn Kinetics (Aerobic Secondary Combustion)
    'afterburn_enabled': {
        key: 'afterburn_enabled',
        label: 'Enable Afterburn',
        shortDesc: 'Secondary aerobic combustion',
        section: 'afterburn',
        solverScope: 'FV',
        tooltip: 'Enables aerobic secondary combustion (afterburning) of under-oxygenated detonation products with atmospheric air.'
    },
    'afterburn_energy': {
        key: 'afterburn_energy',
        label: 'Afterburn Energy (Q_ab)',
        shortDesc: 'Specific secondary combustion heat release',
        unit: 'J/kg',
        section: 'afterburn',
        solverScope: 'FV',
        tooltip: 'Specific chemical heat release Q_ab (J/kg) from secondary oxidation of under-oxidized detonation products (e.g. 1.071e7 J/kg for TNT).'
    },
    'afterburn_fuel_fraction': {
        key: 'afterburn_fuel_fraction',
        label: 'Fuel Fraction (f_fuel)',
        shortDesc: 'Mass fraction of combustible fuel in products',
        unit: 'dim',
        section: 'afterburn',
        solverScope: 'FV',
        tooltip: 'Mass fraction of combustible fuel (CO, soot, H2, unreacted metal) in JWL detonation products (0.0 to 1.0).'
    },
    'afterburn_stoich_ratio': {
        key: 'afterburn_stoich_ratio',
        label: 'Stoichiometric Ratio (s_ratio)',
        shortDesc: 'Air-to-fuel stoichiometric mass ratio',
        unit: 'dim',
        section: 'afterburn',
        solverScope: 'FV',
        tooltip: 'Stoichiometric air-to-fuel mass ratio required for complete aerobic combustion (kg air / kg fuel).'
    },
    'afterburn_ignition_temp': {
        key: 'afterburn_ignition_temp',
        label: 'Ignition Temperature (T_ign)',
        shortDesc: 'Autoignition temperature threshold',
        unit: 'K',
        section: 'afterburn',
        solverScope: 'FV',
        tooltip: 'Minimum mixture temperature required to initiate exothermic afterburn (K).'
    },
    'afterburn_tau_chem': {
        key: 'afterburn_tau_chem',
        label: 'Chemical Timescale (τ_chem)',
        shortDesc: 'High-temperature chemical kinetics time',
        unit: 's',
        section: 'afterburn',
        solverScope: 'FV',
        tooltip: 'High-temperature chemical kinetics timescale tau_chem (seconds).'
    },
    'afterburn_c_edc': {
        key: 'afterburn_c_edc',
        label: 'EDC Turbulent Mixing Coeff (C_edc)',
        shortDesc: 'Eddy dissipation concept turbulent mixing coefficient',
        unit: 'dim',
        section: 'afterburn',
        solverScope: 'FV',
        tooltip: 'Eddy Dissipation Concept coefficient C_edc scaling local turbulent vorticity/strain into chemical mixing rate (k_edc = C_edc * omega).'
    },
    'afterburn_tau_expansion': {
        key: 'afterburn_tau_expansion',
        label: 'Laminar Expansion Timescale (tau_exp)',
        shortDesc: 'Fireball physical expansion timescale (0 = Taylor-Sedov auto)',
        unit: 's',
        section: 'afterburn',
        solverScope: 'FV',
        tooltip: 'Scale-dependent fireball expansion timescale tau_exp. When set to 0, dynamically auto-scaled from Taylor-Sedov blast wave physics.'
    },
    'afterburn_ambient_o2_fraction': {
        key: 'afterburn_ambient_o2_fraction',
        label: 'Ambient O2 Mass Fraction (f_O2)',
        shortDesc: 'Mass fraction of oxidizer in ambient atmosphere',
        unit: 'dim',
        section: 'afterburn',
        solverScope: 'FV',
        tooltip: 'Mass fraction of oxygen in ambient atmosphere (0.233 for standard atmospheric air, 0.0 for pure nitrogen/inert gas, 1.0 for pure oxygen).'
    },
    // JWL Programmed Burn Wavefront Parameters
    'burn_zone_cells': {
        key: 'burn_zone_cells',
        label: 'Burn Zone Width (N_cells)',
        shortDesc: 'Numerical reaction wavefront smearing cells',
        unit: 'cells',
        section: 'programmed_burn',
        solverScope: 'MPM+FV',
        tooltip: 'Number of spatial grid cells N_cells over which programmed detonation wavefront is smoothed to prevent numerical ringing.'
    },
    'tau_burn_min': {
        key: 'tau_burn_min',
        label: 'Min Burn Duration (τ_min)',
        shortDesc: 'Reaction progress timescale lower bound',
        unit: 's',
        section: 'programmed_burn',
        solverScope: 'MPM+FV',
        tooltip: 'Minimum physical duration limiter (s) for programmed burn to ensure stability with ultra-fine grids.'
    },
    // Lee-Tarver Ignition & Growth Kinetics
    'lt_I': {
        key: 'lt_I',
        label: 'Lee-Tarver Ignition Rate (I)',
        shortDesc: 'Hot-spot ignition rate multiplier',
        unit: '1/s',
        section: 'lee_tarver',
        solverScope: 'MPM+FV',
        tooltip: 'Ignition frequency constant I (1/s) for hot-spot formation under shock compression.'
    },
    'lt_a': {
        key: 'lt_a',
        label: 'Lee-Tarver Ignition Comp Thresh (a)',
        shortDesc: 'Critical compression threshold for ignition',
        unit: 'dim',
        section: 'lee_tarver',
        solverScope: 'MPM+FV',
        tooltip: 'Critical volumetric strain parameter a: ignition triggers when (1 - v) > a.'
    },
    'lt_b': {
        key: 'lt_b',
        label: 'Lee-Tarver Ignition Depletion Exp (b)',
        shortDesc: 'Reactant depletion power in ignition',
        unit: 'dim',
        section: 'lee_tarver',
        solverScope: 'MPM+FV',
        tooltip: 'Exponent b on unreacted fraction (1 - λ) in ignition rate law.'
    },
    'lt_x': {
        key: 'lt_x',
        label: 'Lee-Tarver Ignition Comp Exp (x)',
        shortDesc: 'Shock compression sensitivity exponent',
        unit: 'dim',
        section: 'lee_tarver',
        solverScope: 'MPM+FV',
        tooltip: 'Exponent x on (1 - v - a) scaling compression sensitivity in ignition.'
    },
    'lt_G1': {
        key: 'lt_G1',
        label: 'Lee-Tarver Growth Rate 1 (G₁)',
        shortDesc: 'Initial slow burning growth coefficient',
        unit: '1/s',
        section: 'lee_tarver',
        solverScope: 'MPM+FV',
        tooltip: 'Growth constant G1 (1/s) governing deflagration propagation from ignited hot-spots.'
    },
    'lt_c': {
        key: 'lt_c',
        label: 'Lee-Tarver Growth Reactant Exp (c)',
        shortDesc: 'Unreacted reactant power in growth 1',
        unit: 'dim',
        section: 'lee_tarver',
        solverScope: 'MPM+FV',
        tooltip: 'Exponent c on unreacted solid fraction (1 - λ) in growth regime 1.'
    },
    'lt_d': {
        key: 'lt_d',
        label: 'Lee-Tarver Growth Product Exp (d)',
        shortDesc: 'Burned product fraction exponent in growth 1',
        unit: 'dim',
        section: 'lee_tarver',
        solverScope: 'MPM+FV',
        tooltip: 'Exponent d on reacted fraction λ in growth regime 1.'
    },
    'lt_y': {
        key: 'lt_y',
        label: 'Lee-Tarver Growth Pressure Exp (y)',
        shortDesc: 'Pressure sensitivity exponent in growth 1',
        unit: 'dim',
        section: 'lee_tarver',
        solverScope: 'MPM+FV',
        tooltip: 'Pressure dependence exponent y for reaction growth regime 1.'
    },
    'lt_G2': {
        key: 'lt_G2',
        label: 'Lee-Tarver Growth Rate 2 (G₂)',
        shortDesc: 'Fast high-pressure detonation completion rate',
        unit: '1/s',
        section: 'lee_tarver',
        solverScope: 'MPM+FV',
        tooltip: 'Fast reaction rate constant G2 (1/s) governing rapid transition to full detonation.'
    },
    'lt_e': {
        key: 'lt_e',
        label: 'Lee-Tarver Completion Reactant Exp (e)',
        shortDesc: 'Unreacted fraction power in completion 2',
        unit: 'dim',
        section: 'lee_tarver',
        solverScope: 'MPM+FV',
        tooltip: 'Exponent e on (1 - λ) in fast completion regime 2.'
    },
    'lt_g': {
        key: 'lt_g',
        label: 'Lee-Tarver Completion Product Exp (g)',
        shortDesc: 'Product fraction power in completion 2',
        unit: 'dim',
        section: 'lee_tarver',
        solverScope: 'MPM+FV',
        tooltip: 'Exponent g on λ in fast completion regime 2.'
    },
    'lt_z': {
        key: 'lt_z',
        label: 'Lee-Tarver Completion Pressure Exp (z)',
        shortDesc: 'Pressure sensitivity exponent in completion 2',
        unit: 'dim',
        section: 'lee_tarver',
        solverScope: 'MPM+FV',
        tooltip: 'High-pressure sensitivity exponent z in completion regime 2.'
    },
    'lt_F_ig_max': {
        key: 'lt_F_ig_max',
        label: 'Lee-Tarver Max Ignition Progress (F_ig_max)',
        shortDesc: 'Hot-spot ignition cutoff fraction',
        unit: 'dim',
        section: 'lee_tarver',
        solverScope: 'MPM+FV',
        tooltip: 'Upper progress limit F_ig_max beyond which hot-spot ignition shuts off.'
    },
    'lt_F_G1_max': {
        key: 'lt_F_G1_max',
        label: 'Lee-Tarver Max Growth 1 Progress (F_G1_max)',
        shortDesc: 'Intermediate growth cutoff fraction',
        unit: 'dim',
        section: 'lee_tarver',
        solverScope: 'MPM+FV',
        tooltip: 'Upper progress limit F_G1_max beyond which intermediate growth regime 1 terminates.'
    },
    'lt_F_G2_min': {
        key: 'lt_F_G2_min',
        label: 'Lee-Tarver Min Growth 2 Progress (F_G2_min)',
        shortDesc: 'Detonation completion onset fraction',
        unit: 'dim',
        section: 'lee_tarver',
        solverScope: 'MPM+FV',
        tooltip: 'Lower progress threshold F_G2_min above which rapid detonation completion regime 2 activates.'
    },
    // Hyperelastic Models (Yeoh & Mooney-Rivlin)
    'yeoh_c10': {
        key: 'yeoh_c10',
        label: 'Yeoh C10: 1st Invariant Modulus',
        shortDesc: 'Initial shear stiffness coefficient',
        unit: 'Pa',
        section: 'hyperelastic',
        solverScope: 'MPM+FEM',
        tooltip: 'Yeoh strain energy function initial shear modulus parameter C10 (Pa). Corresponds to initial shear modulus mu_0 = 2 * C10.'
    },
    'yeoh_c20': {
        key: 'yeoh_c20',
        label: 'Yeoh C20: Moderate Strain Softening',
        shortDesc: 'Secondary curvature coefficient',
        unit: 'Pa',
        section: 'hyperelastic',
        solverScope: 'MPM+FEM',
        tooltip: 'Yeoh strain energy function parameter C20 (Pa), capturing the moderate-strain softening behavior characteristic of filled elastomers.'
    },
    'yeoh_c30': {
        key: 'yeoh_c30',
        label: 'Yeoh C30: Large Strain Stiffening',
        shortDesc: 'Upturn hardening coefficient',
        unit: 'Pa',
        section: 'hyperelastic',
        solverScope: 'MPM+FEM',
        tooltip: 'Yeoh strain energy function parameter C30 (Pa), capturing the dramatic upturn and chain-locking stiffening at large tensile strains.'
    },
    'mr_c10': {
        key: 'mr_c10',
        label: 'Mooney-Rivlin C10',
        shortDesc: '1st invariant strain energy coefficient',
        unit: 'Pa',
        section: 'hyperelastic',
        solverScope: 'MPM+FEM',
        tooltip: 'Mooney-Rivlin strain energy parameter C10 (Pa), scaling dependence on the first deviatoric invariant I1.'
    },
    'mr_c01': {
        key: 'mr_c01',
        label: 'Mooney-Rivlin C01',
        shortDesc: '2nd invariant strain energy coefficient',
        unit: 'Pa',
        section: 'hyperelastic',
        solverScope: 'MPM+FEM',
        tooltip: 'Mooney-Rivlin strain energy parameter C01 (Pa), scaling dependence on the second deviatoric invariant I2.'
    },
    'k_bulk': {
        key: 'k_bulk',
        label: 'Bulk Modulus (K)',
        shortDesc: 'Volumetric compressibility modulus',
        unit: 'Pa',
        section: 'hyperelastic',
        solverScope: 'MPM+FEM',
        tooltip: 'Hydrostatic bulk modulus K (Pa) governing volumetric penalty and quasi-incompressibility in hyperelastic formulations.'
    },
    // Concrete Damage Plasticity (CDP)
    'cdp_f_t0': {
        key: 'cdp_f_t0',
        label: 'CDP Initial Tensile Strength (f_t0)',
        shortDesc: 'Elastic tensile peak strength',
        unit: 'Pa',
        section: 'cdp',
        solverScope: 'MPM+FEM',
        tooltip: 'Concrete Damage Plasticity initial tensile yield / cracking strength (Pa) initiating tensile softening and stiffness degradation.'
    },
    'cdp_f_c0': {
        key: 'cdp_f_c0',
        label: 'CDP Initial Compressive Yield (f_c0)',
        shortDesc: 'Initial linear compressive limit',
        unit: 'Pa',
        section: 'cdp',
        solverScope: 'MPM+FEM',
        tooltip: 'Concrete Damage Plasticity initial unconfined compressive yield stress (Pa) demarcating linear elasticity from compressive plasticity.'
    },
    'cdp_g_f': {
        key: 'cdp_g_f',
        label: 'CDP Tensile Fracture Energy (G_f)',
        shortDesc: 'Mode I specific fracture energy',
        unit: 'N/m',
        section: 'cdp',
        solverScope: 'MPM+FEM',
        tooltip: 'Specific Mode I tensile fracture energy G_f (N/m = J/m²) regularizing energy dissipation across crack localization bands.'
    },
    'cdp_l_ch': {
        key: 'cdp_l_ch',
        label: 'CDP Characteristic Length (l_ch)',
        shortDesc: 'Crack band regularization length',
        unit: 'm',
        section: 'cdp',
        solverScope: 'MPM+FEM',
        tooltip: 'Characteristic crack band width l_ch (m) based on local element/cell resolution for objective mesh-independent softening.'
    },
    // Hill48 Orthotropic Plasticity
    'hill_F': {
        key: 'hill_F',
        label: 'Hill48 Parameter F',
        shortDesc: 'Anisotropic yield coefficient F',
        unit: 'dim',
        section: 'hill48',
        solverScope: 'MPM+FEM',
        tooltip: 'Hill (1948) quadratic anisotropic yield function coefficient F.'
    },
    'hill_G': {
        key: 'hill_G',
        label: 'Hill48 Parameter G',
        shortDesc: 'Anisotropic yield coefficient G',
        unit: 'dim',
        section: 'hill48',
        solverScope: 'MPM+FEM',
        tooltip: 'Hill (1948) quadratic anisotropic yield function coefficient G.'
    },
    'hill_H': {
        key: 'hill_H',
        label: 'Hill48 Parameter H',
        shortDesc: 'Anisotropic yield coefficient H',
        unit: 'dim',
        section: 'hill48',
        solverScope: 'MPM+FEM',
        tooltip: 'Hill (1948) quadratic anisotropic yield function coefficient H.'
    },
    'hill_L': {
        key: 'hill_L',
        label: 'Hill48 Parameter L',
        shortDesc: 'Anisotropic shear yield coefficient L',
        unit: 'dim',
        section: 'hill48',
        solverScope: 'MPM+FEM',
        tooltip: 'Hill (1948) quadratic anisotropic shear yield coefficient L (yz shear plane).'
    },
    'hill_M': {
        key: 'hill_M',
        label: 'Hill48 Parameter M',
        shortDesc: 'Anisotropic shear yield coefficient M',
        unit: 'dim',
        section: 'hill48',
        solverScope: 'MPM+FEM',
        tooltip: 'Hill (1948) quadratic anisotropic shear yield coefficient M (xz shear plane).'
    },
    'hill_N': {
        key: 'hill_N',
        label: 'Hill48 Parameter N',
        shortDesc: 'Anisotropic shear yield coefficient N',
        unit: 'dim',
        section: 'hill48',
        solverScope: 'MPM+FEM',
        tooltip: 'Hill (1948) quadratic anisotropic shear yield coefficient N (xy in-plane shear).'
    },
    'hill_sigma_y0': {
        key: 'hill_sigma_y0',
        label: 'Hill48 Reference Yield (σ_y0)',
        shortDesc: 'Reference isotropic baseline yield',
        unit: 'Pa',
        section: 'hill48',
        solverScope: 'MPM+FEM',
        tooltip: 'Reference isotropic yield stress sigma_y0 (Pa) for Hill48 orthotropic equivalent plastic strain evolution.'
    },
    'tait_gamma': {
        key: 'tait_gamma',
        label: 'Tait Adiabatic Exponent (γ)',
        shortDesc: 'Tait compressibility index (7.15 for water)',
        unit: 'dim',
        section: 'tait_water',
        solverScope: 'ALL',
        tooltip: 'Empirical adiabatic exponent gamma in modified Tait EOS (p = B * [(rho/rho0)^gamma - 1] + p0). Typically 7.15 for pure liquid water.'
    },
    'tait_B': {
        key: 'tait_B',
        label: 'Tait Bulk Pressure Constant (B)',
        shortDesc: 'Reference Tait pressure parameter',
        unit: 'Pa',
        section: 'tait_water',
        solverScope: 'ALL',
        tooltip: 'Bulk reference pressure constant B (Pa) in Tait EOS, related to reference bulk modulus K0 = gamma * B. Calibrated to 3.039e8 Pa for fresh water.'
    },
    'tait_rho0': {
        key: 'tait_rho0',
        label: 'Reference Water Density (ρ₀)',
        shortDesc: 'Uncompressed liquid reference density',
        unit: 'kg/m³',
        section: 'tait_water',
        solverScope: 'ALL',
        tooltip: 'Reference density rho0 of liquid water at 1 atm and 20 deg C (1000 kg/m³ fresh water, 1025 kg/m³ seawater).'
    },
    'tait_c0': {
        key: 'tait_c0',
        label: 'Acoustic Sound Speed (c₀)',
        shortDesc: 'Reference sound speed in uncompressed fluid',
        unit: 'm/s',
        section: 'tait_water',
        solverScope: 'ALL',
        tooltip: 'Acoustic wave speed c0 in undisturbed water at reference state (1482 m/s at 20 deg C). Governs acoustic CFL stability.'
    },
    'tait_p_cav': {
        key: 'tait_p_cav',
        label: 'Cavitation Pressure Limit (p_cav)',
        shortDesc: 'Minimum allowable tensile fluid pressure',
        unit: 'Pa',
        section: 'tait_water',
        solverScope: 'ALL',
        tooltip: 'Negative pressure cutoff limit enforcing hydrodynamic cavitation under tensile rarefaction waves (0.0 Pa for absolute pressure, -100 kPa for gauge pressure).'
    },
    'tait_p0': {
        key: 'tait_p0',
        label: 'Ambient Reference Pressure (p₀)',
        shortDesc: 'Ambient/atmospheric reference pressure',
        unit: 'Pa',
        section: 'tait_water',
        solverScope: 'ALL',
        tooltip: 'Ambient/atmospheric reference pressure p0 (101325.0 Pa for absolute pressure simulations, 0.0 Pa for gauge pressure). Added to Tait volumetric compression pressure.'
    },
    'tait_viscosity': {
        key: 'tait_viscosity',
        label: 'Dynamic Shear Viscosity (μ)',
        shortDesc: 'Newtonian fluid dynamic shear viscosity',
        unit: 'Pa·s',
        section: 'tait_water',
        solverScope: 'ALL',
        tooltip: 'Newtonian dynamic shear viscosity mu (Pa s) for viscous stress deviator tau = 2 * mu * dev(D). Standard value is 1.002e-3 Pa s.'
    },
    'tait_gruneisen': {
        key: 'tait_gruneisen',
        label: 'Water Grüneisen Parameter (Γ₀)',
        shortDesc: 'Thermal shock coupling Grüneisen coefficient',
        unit: 'dim',
        section: 'tait_water',
        solverScope: 'ALL',
        tooltip: 'Dimensionless Grüneisen parameter Gamma_0 for liquid water shock heating (typically 0.28). Coupes internal energy to pressure in caloric Tait variants.'
    },
    'tait_variant': {
        key: 'tait_variant',
        label: 'Tait Formulation Variant',
        shortDesc: '0: Isentropic, 1: Caloric Grüneisen, 2: Shock Hugoniot',
        unit: 'enum',
        section: 'tait_water',
        solverScope: 'ALL',
        tooltip: 'Selects the water EOS formulation: 0 = Isentropic barotropic p(rho) (Cole 1948); 1 = Caloric energy-coupled p(rho, e) with Grüneisen thermal coupling (Kirkwood-Bethe); 2 = Linear shock Hugoniot reference curve Us = c0 + s*up.'
    },
    'rht_f_el_c': {
        key: 'rht_f_el_c',
        label: 'RHT Elastic-to-Compressive Ratio (f_el / f_c)',
        shortDesc: 'Initial elastic limit cap ratio in RHT concrete',
        unit: 'dim',
        section: 'rht',
        solverScope: 'MPM+FEM',
        tooltip: 'Ratio between initial compressive elastic yield limit f_el and uniaxial compressive strength f_c (typically 0.53 for normal-strength concrete per Riedel-Hiermaier-Thoma 1999).'
    },
    'cs_C': {
        key: 'cs_C',
        label: 'Cowper-Symonds Strain Rate Constant (C)',
        shortDesc: 'Viscoplastic reference strain rate denominator C',
        unit: '1/s',
        section: 'cowper_symonds',
        solverScope: 'MPM+FEM',
        tooltip: 'Cowper-Symonds viscoplastic strain-rate parameter C in sigma_y,dyn = sigma_y,stat * (1 + (eps_dot / C)^(1/P)). Set 0 to disable rate scaling (40.4 /s for structural mild steel).'
    },
    'cs_P': {
        key: 'cs_P',
        label: 'Cowper-Symonds Exponent (P)',
        shortDesc: 'Strain-rate sensitivity power exponent P',
        unit: 'dim',
        section: 'cowper_symonds',
        solverScope: 'MPM+FEM',
        tooltip: 'Cowper-Symonds strain-rate power exponent P (5.0 for mild steel, 4.0 for Al 6061-T6). Dynamic enhancement scales with (eps_dot / C)^(1 / P).'
    },
    'dp_cohesion': {
        key: 'dp_cohesion',
        label: 'Cohesion Intercept (c)',
        shortDesc: 'Zero-confining shear cohesion strength',
        unit: 'Pa',
        section: 'geomaterial',
        solverScope: 'MPM+FEM',
        tooltip: 'Geomaterial cohesion intercept c (Pa) at zero normal stress for Drucker-Prager, Mohr-Coulomb (*MAT_173), and Geological Cap (*MAT_025) yield surfaces.'
    },
    'dp_friction_angle': {
        key: 'dp_friction_angle',
        label: 'Internal Friction Angle (φ)',
        shortDesc: 'Shear friction angle in degrees',
        unit: 'deg',
        section: 'geomaterial',
        solverScope: 'MPM+FEM',
        tooltip: 'Internal friction angle phi (degrees, 0-55 deg) governing pressure-dependent shear strength tau = c + sigma_n * tan(phi) in Drucker-Prager and Mohr-Coulomb models.'
    },
    'dp_dilatancy_angle': {
        key: 'dp_dilatancy_angle',
        label: 'Dilatancy Angle (ψ)',
        shortDesc: 'Plastic volumetric expansion flow angle',
        unit: 'deg',
        section: 'geomaterial',
        solverScope: 'MPM+FEM',
        tooltip: 'Non-associated plastic flow dilatancy angle psi (degrees, 0 <= psi <= phi) controlling volumetric expansion under shear distortion.'
    },
    'dp_tensile_cutoff': {
        key: 'dp_tensile_cutoff',
        label: 'Geomaterial Tensile Cutoff (σ_t)',
        shortDesc: 'Maximum hydrostatic or Rankine tensile capacity',
        unit: 'Pa',
        section: 'geomaterial',
        solverScope: 'MPM+FEM',
        tooltip: 'Maximum allowable tensile stress limit (Pa) capping the conical Drucker-Prager / Mohr-Coulomb / Hoek-Brown / Crushable Foam tensile envelope.'
    },
    'dp_hardening_modulus': {
        key: 'dp_hardening_modulus',
        label: 'Cohesion Hardening Modulus (H_p)',
        shortDesc: 'Linear cohesive hardening slope with plastic strain',
        unit: 'Pa',
        section: 'geomaterial',
        solverScope: 'MPM+FEM',
        tooltip: 'Slope H_p (Pa) updating effective cohesion c_eff = c + H_p * eps_p in Drucker-Prager, Mohr-Coulomb, and Geological Cap shear cones.'
    },
    'k0_earth_pressure': {
        key: 'k0_earth_pressure',
        label: 'At-Rest Earth Pressure Coeff (K₀)',
        shortDesc: 'Lateral-to-vertical geostatic stress ratio sigma_h / sigma_v',
        unit: 'dim',
        section: 'geomaterial',
        solverScope: 'MPM+FEM',
        tooltip: 'Jaky at-rest earth pressure coefficient K0 = 1 - sin(phi) used to initialize depth-dependent overburden geostatic stress fields.'
    },
    'cap_X0': {
        key: 'cap_X0',
        label: 'Initial Cap Apex Pressure (X₀)',
        shortDesc: 'Initial hydrostatic pore-collapse yield pressure',
        unit: 'Pa',
        section: 'geological_cap',
        solverScope: 'MPM+FEM',
        tooltip: 'Initial hydrostatic cap apex X0 (Pa) marking the onset of irreversible volumetric pore compaction in the DiMaggio-Sandler Geological Cap (*MAT_025) model.'
    },
    'cap_W': {
        key: 'cap_W',
        label: 'Maximum Plastic Volumetric Strain (W)',
        shortDesc: 'Asymptotic pore compaction capacity',
        unit: 'dim',
        section: 'geological_cap',
        solverScope: 'MPM+FEM',
        tooltip: 'Maximum irreversible plastic volumetric compaction strain W (solid porosity minus bound limit, e.g. 0.08-0.25 for sands and clays).'
    },
    'cap_D1': {
        key: 'cap_D1',
        label: 'Cap Hardening Linear Coeff (D₁)',
        shortDesc: 'First-order pressure exponent in compaction law',
        unit: '1/Pa',
        section: 'geological_cap',
        solverScope: 'MPM+FEM',
        tooltip: 'Linear cap hardening coefficient D1 (Pa^-1) in eps_v^p = W * (1 - exp(-D1*(X - X0) - D2*(X - X0)^2)).'
    },
    'cap_D2': {
        key: 'cap_D2',
        label: 'Cap Hardening Quadratic Coeff (D₂)',
        shortDesc: 'Second-order compaction stiffness coefficient',
        unit: '1/Pa²',
        section: 'geological_cap',
        solverScope: 'MPM+FEM',
        tooltip: 'Quadratic cap hardening coefficient D2 (Pa^-2) controlling high-pressure lock-up stiffening during strong shock compaction.'
    },
    'cap_R': {
        key: 'cap_R',
        label: 'Cap Ellipticity Aspect Ratio (R)',
        shortDesc: 'Ratio of hydrostatic axis to deviatoric cap semi-axis',
        unit: 'dim',
        section: 'geological_cap',
        solverScope: 'MPM+FEM',
        tooltip: 'Ratio R (typically 1.5-4.0) between horizontal hydrostatic cap extent (X - p_a) and vertical deviatoric shear intercept on the p-q ellipse.'
    },
    'jh2_sigma_hel': {
        key: 'jh2_sigma_hel',
        label: 'JH-2 Hugoniot Elastic Limit Stress (σ_HEL)',
        shortDesc: 'Axial shock stress at the Hugoniot Elastic Limit',
        unit: 'Pa',
        section: 'jh2_ceramic',
        solverScope: 'MPM+FEM',
        tooltip: 'Uniaxial strain axial stress sigma_HEL (Pa) at the Hugoniot Elastic Limit, used to normalize ceramic deviatoric strength sigma_star = sigma_eq / sigma_HEL.'
    },
    'jh2_p_hel': {
        key: 'jh2_p_hel',
        label: 'JH-2 Pressure at HEL (P_HEL)',
        shortDesc: 'Hydrostatic pressure component at the HEL',
        unit: 'Pa',
        section: 'jh2_ceramic',
        solverScope: 'MPM+FEM',
        tooltip: 'Hydrostatic pressure P_HEL (Pa) at the Hugoniot Elastic Limit, normalizing P* = P / P_HEL and T* = T_max / P_HEL.'
    },
    'jh2_t_max': {
        key: 'jh2_t_max',
        label: 'JH-2 Spall Tensile Strength (T_max)',
        shortDesc: 'Maximum hydrostatic tensile strength',
        unit: 'Pa',
        section: 'jh2_ceramic',
        solverScope: 'MPM+FEM',
        tooltip: 'Maximum intact hydrostatic tensile stress T_max (Pa) before spall/tensile damage softening.'
    },
    'jh2_A': {
        key: 'jh2_A',
        label: 'JH-2 Intact Strength Coeff (A)',
        shortDesc: 'Intact ceramic strength prefactor A',
        unit: 'dim',
        section: 'jh2_ceramic',
        solverScope: 'MPM+FEM',
        tooltip: 'Dimensionless intact normalized strength coefficient A in sigma_i* = A * (P* + T*)^N * (1 + C * ln(eps_dot*)).'
    },
    'jh2_N': {
        key: 'jh2_N',
        label: 'JH-2 Intact Pressure Exponent (N)',
        shortDesc: 'Intact normalized pressure power N',
        unit: 'dim',
        section: 'jh2_ceramic',
        solverScope: 'MPM+FEM',
        tooltip: 'Dimensionless pressure-hardening exponent N for intact ceramic strength envelope.'
    },
    'jh2_B': {
        key: 'jh2_B',
        label: 'JH-2 Fractured Strength Coeff (B)',
        shortDesc: 'Fully damaged granular ceramic strength prefactor B',
        unit: 'dim',
        section: 'jh2_ceramic',
        solverScope: 'MPM+FEM',
        tooltip: 'Dimensionless fractured ceramic strength coefficient B in sigma_f* = B * (P*)^M * (1 + C * ln(eps_dot*)) at D = 1.'
    },
    'jh2_M': {
        key: 'jh2_M',
        label: 'JH-2 Fractured Pressure Exponent (M)',
        shortDesc: 'Fractured pressure-friction exponent M',
        unit: 'dim',
        section: 'jh2_ceramic',
        solverScope: 'MPM+FEM',
        tooltip: 'Dimensionless pressure exponent M controlling frictional strength of pulverized ceramic rubble.'
    },
    'jh2_C': {
        key: 'jh2_C',
        label: 'JH-2 Strain Rate Constant (C)',
        shortDesc: 'Logarithmic strain-rate hardening coefficient',
        unit: 'dim',
        section: 'jh2_ceramic',
        solverScope: 'MPM+FEM',
        tooltip: 'Logarithmic strain-rate multiplier C in (1 + C * ln(max(1, eps_dot))). Typically 0.005-0.015 for armor ceramics.'
    },
    'jh2_D1': {
        key: 'jh2_D1',
        label: 'JH-2 Damage Coeff (D₁)',
        shortDesc: 'Plastic failure strain prefactor D1',
        unit: 'dim',
        section: 'jh2_ceramic',
        solverScope: 'MPM+FEM',
        tooltip: 'First fracture strain parameter D1 in eps_p,f = D1 * (P* + T*)^D2 governing brittle ceramic damage accumulation.'
    },
    'jh2_D2': {
        key: 'jh2_D2',
        label: 'JH-2 Damage Exponent (D₂)',
        shortDesc: 'Pressure-confinement ductility exponent D2',
        unit: 'dim',
        section: 'jh2_ceramic',
        solverScope: 'MPM+FEM',
        tooltip: 'Pressure sensitivity exponent D2 increasing fracture strain under confined hydrostatic pressure.'
    },
    'jh2_K1': {
        key: 'jh2_K1',
        label: 'JH-2 Bulk Modulus (K₁)',
        shortDesc: 'Linear polynomial EOS bulk modulus K1',
        unit: 'Pa',
        section: 'jh2_ceramic',
        solverScope: 'MPM+FEM',
        tooltip: 'Linear bulk modulus K1 (Pa) in JH-2 polynomial EOS P = K1*mu + K2*mu^2 + K3*mu^3 + delta_P.'
    },
    'jh2_K2': {
        key: 'jh2_K2',
        label: 'JH-2 Quadratic EOS Coeff (K₂)',
        shortDesc: 'Second-order volumetric compression modulus K2',
        unit: 'Pa',
        section: 'jh2_ceramic',
        solverScope: 'MPM+FEM',
        tooltip: 'Quadratic volumetric compression stiffening modulus K2 (Pa) for mu >= 0.'
    },
    'jh2_K3': {
        key: 'jh2_K3',
        label: 'JH-2 Cubic EOS Coeff (K₃)',
        shortDesc: 'Third-order volumetric compression modulus K3',
        unit: 'Pa',
        section: 'jh2_ceramic',
        solverScope: 'MPM+FEM',
        tooltip: 'Cubic volumetric compression EOS modulus K3 (Pa) for extreme shock compression.'
    },
    'jh2_beta': {
        key: 'jh2_beta',
        label: 'JH-2 Dilatancy Bulking Factor (β)',
        shortDesc: 'Fraction of deviatoric strain energy converted to bulking pressure',
        unit: 'dim',
        section: 'jh2_ceramic',
        solverScope: 'MPM+FEM',
        tooltip: 'Fraction beta (0.0-1.0) of lost elastic shear energy converted into irreversible dilatational pressure delta_P upon fracture.'
    },
    'hb_sigma_ci': {
        key: 'hb_sigma_ci',
        label: 'Hoek-Brown Intact Rock UCS (σ_ci)',
        shortDesc: 'Unconfined compressive strength of intact rock cores',
        unit: 'Pa',
        section: 'hoek_brown',
        solverScope: 'MPM+FEM',
        tooltip: 'Uniaxial compressive strength sigma_ci (Pa) of intact unjointed rock core specimens (Hoek-Brown 2002).'
    },
    'hb_mi': {
        key: 'hb_mi',
        label: 'Hoek-Brown Intact Rock Constant (m_i)',
        shortDesc: 'Petrology friction/interlock constant (7-33)',
        unit: 'dim',
        section: 'hoek_brown',
        solverScope: 'MPM+FEM',
        tooltip: 'Material constant m_i reflecting intact rock grain interlocking (~7 shale, 12 limestone, 17 sandstone, 25 basalt, 32 granite).'
    },
    'hb_gsi': {
        key: 'hb_gsi',
        label: 'Geological Strength Index (GSI)',
        shortDesc: 'Rock-mass jointing & weathering quality index (5-100)',
        unit: 'dim',
        section: 'hoek_brown',
        solverScope: 'MPM+FEM',
        tooltip: 'Rock mass quality rating GSI (5 = heavily sheared fault gouge, 100 = massive unjointed intact rock) scaling mb, s, and a.'
    },
    'hb_D': {
        key: 'hb_D',
        label: 'Blast Disturbance Factor (D)',
        shortDesc: 'Blast-induced rock mass fracture disturbance (0.0-1.0)',
        unit: 'dim',
        section: 'hoek_brown',
        solverScope: 'MPM+FEM',
        tooltip: 'Rock-mass disturbance factor D (0.0 = undisturbed excavation/in-situ, 1.0 = severe surface blast damage).'
    },
    'foam_plateau_stress': {
        key: 'foam_plateau_stress',
        label: 'Foam Plateau Crushing Stress (σ_p)',
        shortDesc: 'Constant cell-buckling plateau crush stress',
        unit: 'Pa',
        section: 'crushable_foam',
        solverScope: 'MPM+FEM',
        tooltip: 'Constant plateau yield strength sigma_p (Pa) during cellular pore collapse prior to densification lock-up (*MAT_063 / Deshpande-Fleck).'
    },
    'foam_densification_strain': {
        key: 'foam_densification_strain',
        label: 'Foam Lock-Up Strain (ε_D)',
        shortDesc: 'Volumetric compaction strain triggering solid lock-up',
        unit: 'dim',
        section: 'crushable_foam',
        solverScope: 'MPM+FEM',
        tooltip: 'Characteristic volumetric lock-up strain eps_D (typically 0.45-0.80) beyond which exponential densification stiffening engages.'
    },
    'foam_alpha': {
        key: 'foam_alpha',
        label: 'Deshpande-Fleck Yield Shape Factor (α)',
        shortDesc: 'Ratio governing deviatoric-to-hydrostatic ellipse shape',
        unit: 'dim',
        section: 'crushable_foam',
        solverScope: 'MPM+FEM',
        tooltip: 'Shape factor alpha in beta^2*(q^2 + alpha^2 * p^2) <= sigma_c^2. Set alpha = 2.121 (3/sqrt(2)) for plastic Poisson ratio nu_p = 0.'
    },
    'foam_hardening': {
        key: 'foam_hardening',
        label: 'Foam Linear Hardening Slope (H_foam)',
        shortDesc: 'Linear plateau slope during progressive crushing',
        unit: 'Pa',
        section: 'crushable_foam',
        solverScope: 'MPM+FEM',
        tooltip: 'Linear tangent hardening modulus H_foam (Pa) prior to exponential cell-wall contact densification.'
    },
    'sg_Y0': {
        key: 'sg_Y0',
        label: 'Steinberg-Guinan Initial Yield (Y₀)',
        shortDesc: 'Initial quasi-static reference yield stress Y0',
        unit: 'Pa',
        section: 'steinberg_guinan',
        solverScope: 'MPM+FEM',
        tooltip: 'Initial reference yield strength Y0 (Pa) in Steinberg-Guinan (*MAT_011) metal viscoplasticity.'
    },
    'sg_Ymax': {
        key: 'sg_Ymax',
        label: 'Steinberg-Guinan Work-Hardened Cap (Y_max)',
        shortDesc: 'Upper saturation cap on work hardening before P/T scaling',
        unit: 'Pa',
        section: 'steinberg_guinan',
        solverScope: 'MPM+FEM',
        tooltip: 'Maximum saturated athermal work-hardened yield stress Y_max (Pa) before multiplying by pressure-temperature factor G(P,T)/G0.'
    },
    'sg_beta': {
        key: 'sg_beta',
        label: 'Steinberg-Guinan Hardening Coeff (β)',
        shortDesc: 'Dimensionless plastic work-hardening factor beta',
        unit: 'dim',
        section: 'steinberg_guinan',
        solverScope: 'MPM+FEM',
        tooltip: 'Work-hardening factor beta in Y_work = min(Y_max, Y0 * (1 + beta * eps_p)^n).'
    },
    'sg_n': {
        key: 'sg_n',
        label: 'Steinberg-Guinan Hardening Exponent (n)',
        shortDesc: 'Work-hardening power exponent n',
        unit: 'dim',
        section: 'steinberg_guinan',
        solverScope: 'MPM+FEM',
        tooltip: 'Power-law strain-hardening exponent n (0.10-0.50) in Steinberg-Guinan work hardening.'
    },
    'sg_bp': {
        key: 'sg_bp',
        label: 'Pressure Hardening Slope (b_p = G\'_p / G₀)',
        shortDesc: 'Normalized shear modulus sensitivity to pressure',
        unit: '1/Pa',
        section: 'steinberg_guinan',
        solverScope: 'MPM+FEM',
        tooltip: 'Pressure derivative b_p = (1/G0)*(dG/dP) (Pa^-1, typically 1e-11 to 6.5e-11 Pa^-1) stiffening G and Y under megabar shock.'
    },
    'sg_bT': {
        key: 'sg_bT',
        label: 'Thermal Softening Slope (b_T = -G\'_T / G₀)',
        shortDesc: 'Normalized shear modulus thermal softening magnitude',
        unit: '1/K',
        section: 'steinberg_guinan',
        solverScope: 'MPM+FEM',
        tooltip: 'Thermal softening magnitude b_T = |G\'_T / G0| (K^-1, typically 1e-4 to 6.5e-4 K^-1) reducing shear stiffness toward T_melt.'
    },
    'ideal_gamma': {
        key: 'ideal_gamma',
        label: 'Adiabatic Ratio (γ = Cp/Cv)',
        shortDesc: 'Specific heat ratio gamma for Ideal Gas EOS',
        unit: 'dim',
        section: 'ideal_gas',
        solverScope: 'ALL',
        tooltip: 'Specific heat ratio gamma = Cp / Cv used by MPM/FEM/FV Ideal Gas EOS: p = (gamma - 1) * rho * e (1.40 diatomic air, 1.667 noble monatomic).'
    },
    'ideal_R': {
        key: 'ideal_R',
        label: 'Specific Gas Constant (R_specific)',
        shortDesc: 'Specific ideal gas constant R_u / M_molar',
        unit: 'J/(kg·K)',
        section: 'ideal_gas',
        solverScope: 'ALL',
        tooltip: 'Specific gas constant R_specific (J/(kg K)) in p = rho * R_specific * T (287.058 for dry air, 2077.1 for Helium, 188.92 for CO2).'
    }
};

export interface MPMCategoryGroup {
    category: string;
    presets: string[];
}

export const MPM_MATERIAL_CATEGORIES: MPMCategoryGroup[] = [
    {
        category: 'Structural & Military Steels',
        presets: [
            'Structural Steel (A36)',
            'Steel S275',
            'Steel S355',
            'Steel S460',
            'Steel 1006',
            'Steel 1020',
            'AISI 4150 Steel',
            'AISI 4340 Steel',
            'AISI 4340 (Penetrator Nose / 55-58 HRC)',
            'AISI 4340 (Shell Base / 32-36 HRC)',
            'AISI 4340 (Annealed)',
            'AISI 4340 (Normalized)',
            'AISI 4340 (Q&T 315°C / 48 HRC)',
            'AISI 4340 (Q&T 425°C / 42 HRC)',
            'AISI 4340 (Q&T 540°C / 36 HRC)',
            'AISI 4340 (Q&T 650°C / 27 HRC)',
            'Krupp E22 Steel',
            'US Class 4 RHA (WWII AXS-488)',
            'Q1N (HY-80 Naval Steel)',
            'HY-100 Steel',
            'RHA (Rolled Homogeneous Armor)',
            'AR550',
            'AR550 (As-Quenched / 570 HBW)',
            'AR550 (Tempered 300°C / 500 HBW)',
            'Armox 500T',
            'Armox 600T',
            'Weldox 700E',
            'Weldox 900E',
            'Stainless Steel 304',
            'Stainless Steel 316L',
            'Tool Steel D2',
            'AP M2 Core Steel (AISI 4063/4068, 62 HRC)',
            'AISI 52100 Bearing Steel (62 HRC)'
        ]
    },
    {
        category: 'Light Alloys & Refractory Metals',
        presets: [
            'Aluminum 6061-T6',
            'Aluminum 7075-T6',
            'Aluminum 2024-T3',
            'Aluminum 1100-O',
            'Aluminum 5083-H116',
            'Copper (OFHC)',
            'Copper (C11000)',
            'Brass 260 (Cartridge Brass)',
            'Bronze (C93200)',
            'Titanium Ti-6Al-4V',
            'Titanium CP (Grade 2)',
            'Tantalum (Pure)',
            'Tungsten (Pure)',
            'Tungsten Heavy Alloy (W-Ni-Fe)',
            'Depleted Uranium (DU-0.75Ti)',
            'Lead (Chemical Pure)',
            'Lead-Antimony (PbSb10 / Ball Core)',
            'Lead Alloy (.22 LR Match / ~1-2% Sb)',
            'Nickel 200',
            'Inconel 718',
            'Beryllium (S-200F)'
        ]
    },
    {
        category: 'Concrete & Masonry Strength Grades',
        presets: [
            'Normal-Strength Concrete C20/25 (20 MPa)',
            'Standard Structural Concrete C30/37 (30 MPa)',
            'High-Strength Concrete C50/60 (50 MPa)',
            'Ultra-High Performance Concrete C100/115 (100 MPa)',
            'UHPC / Ductal (150 MPa)',
            'Fiber-Reinforced Concrete (FRC 60 MPa)',
            'Clay Brick Masonry',
            'Aerated Autoclaved Concrete (AAC)'
        ]
    },
    {
        category: 'Soils, Rocks & Geomaterial Strengths',
        presets: [
            'Soft Marine Clay (Cu = 25 kPa)',
            'Stiff Silty Clay (Cu = 100 kPa)',
            'Saturated Mud / Slurry (Geotechnical Soil)',
            'Loose Dry Sand (Dr = 30%)',
            'Dense Compacted Sand (Dr = 85%)',
            'Compacted Gravel Subgrade',
            'Westerly Granite',
            'Basalt (Hard Igneous Rock)',
            'Berea Sandstone',
            'Limestone (Solnhofen)',
            'Shale (Sedimentary Rock)',
            'Ice / Permafrost (-5°C)'
        ]
    },
    {
        category: 'Energetic Solids & Unreacted Explosives',
        presets: [
            'Aluminized ANFO (Unreacted)',
            'Ammonal (Unreacted)',
            'ANFO (Unreacted)',
            'Baratol (Unreacted)',
            'C-4 (Unreacted)',
            'Composition A-3 (Unreacted)',
            'Composition B (Unreacted)',
            'Composition C-3 (Unreacted)',
            'Cyclotol (Unreacted)',
            'Heavy ANFO (Unreacted)',
            'HMX (Unreacted)',
            'LX-04 (Unreacted)',
            'LX-07 (Unreacted)',
            'LX-10 (Unreacted)',
            'LX-14 (Unreacted)',
            'LX-17 (Unreacted)',
            'Mining Emulsion (Unreacted)',
            'Nitromethane (Unreacted)',
            'Octol (Unreacted)',
            'PBX 9404 (Unreacted)',
            'PBX 9501 (Unreacted)',
            'PBX 9502 (Unreacted)',
            'PE-10 (Unreacted)',
            'PE-12 (Unreacted)',
            'PE-4 (Unreacted)',
            'PE-8 (Unreacted)',
            'Pentolite (Unreacted)',
            'PETN (Unreacted)',
            'RDX (Unreacted)',
            'TATB (Unreacted)',
            'Tetryl (Unreacted)',
            'TNT (Unreacted)',
            'Water Gel (Unreacted)'
        ]
    },
    {
        category: 'Polymers & High-Performance Thermoplastics',
        presets: [
            'Polycarbonate (Lexan)',
            'UHMWPE',
            'PMMA (Acrylic / Plexiglas)',
            'Nylon 6-6',
            'PTFE (Teflon)',
            'PEEK',
            'Kevlar-Epoxy Composite'
        ]
    },
    {
        category: 'Technical Ceramics & Armor Glasses',
        presets: [
            'Boron Carbide (B4C)',
            'Silicon Carbide (SiC)',
            'Alumina (Al2O3 - 99.5%)',
            'Soda-Lime Glass',
            'Fused Silica Glass',
            'Titanium Diboride (TiB2)'
        ]
    },
    {
        category: 'Soft Materials, Bio-Surrogates & Composites',
        presets: [
            'Ballistic Gelatin (10% 4°C)',
            'Ballistic Gelatin (20% 4°C)',
            'Silicone Gel / Soft Tissue Surrogate',
            'Hydrogel / Soft Polymer (Tissue Simulant)',
            'Water (Hydrodynamic Shock)',
            'Al-PTFE Reactive Material',
            'Al-Al2O3 MMC'
        ]
    },
    {
        category: 'Ideal Gas Presets (Eulerian CFD)',
        presets: [
            'Air (Standard STP, gamma=1.4)',
            'Air (Dry Sea-Level STP)',
            'Air (Stratosphere 20km)',
            'Air (High-Temperature Shock 1000K)',
            'Nitrogen (N2, gamma=1.40)',
            'Oxygen (O2, gamma=1.40)',
            'Helium (Noble, gamma=1.667)',
            'Argon (Noble, gamma=1.667)',
            'Neon (Noble, gamma=1.667)',
            'Krypton (Noble, gamma=1.667)',
            'Xenon (Noble, gamma=1.667)',
            'Hydrogen (H2, gamma=1.41)',
            'Methane (CH4, gamma=1.32)',
            'Propane (C3H8, gamma=1.13)',
            'Ethylene (C2H4, gamma=1.24)',
            'Acetylene (C2H2, gamma=1.23)',
            'Carbon Monoxide (CO, gamma=1.40)',
            'Carbon Dioxide (CO2, gamma=1.30)',
            'Sulfur Hexafluoride (SF6, gamma=1.09)',
            'Ammonia (NH3, gamma=1.31)',
            'Nitrous Oxide (N2O, gamma=1.30)',
            'Water Vapor / Steam (H2O, gamma=1.33)',
            'Chlorine (Cl2, gamma=1.34)'
        ]
    },
    {
        category: 'JWL Detonation Gas Presets (Eulerian CFD)',
        presets: [
            'TNT (Trinitrotoluene)',
            'Ammonium Picrate (Explosive D)',
            'C-4 (Composition 4)',
            'Composition B (Comp B)',
            'PETN (Pentaerythritol Tetranitrate)',
            'HMX (Octogen / EDC37)',
            'RDX (Hexogen / Cyclonite)',
            'PBX 9501',
            'PBX 9502',
            'LX-04',
            'LX-07',
            'LX-10',
            'LX-14',
            'LX-17',
            'Pentolite 50/50',
            'Tetryl',
            'Nitromethane',
        ]
    },
    {
        category: 'CREST Reactive Burn Presets',
        presets: [
            'EDC37 (CREST Reactive Burn)',
            'PBX 9502 (CREST Reactive Burn)',
        ]
    },
    {
        category: 'Lee-Tarver Ignition & Growth Presets',
        presets: [
            'PBX 9501 (LLNL Ignition & Growth)',
            'C-4 (LLNL Ignition & Growth)',
            'Composition B (LLNL Ignition & Growth, PARTIAL)',
        ]
    },
    {
        category: 'JWL Programmed Burn Presets',
        presets: [
            'C-4 (Composition C-4) - JWL Programmed Burn',
            'TNT (Trinitrotoluene) - JWL Programmed Burn',
            'Composition B (Comp B) - JWL Programmed Burn',
            'PETN (Pentaerythritol Tetranitrate) - JWL Programmed Burn',
            'HMX (Octogen) - JWL Programmed Burn',
            'RDX (Hexogen) - JWL Programmed Burn',
            'PBX 9404 (HMX/NC 94/3) - JWL Programmed Burn',
            'PBX 9501 (HMX/Estane 95/5) - JWL Programmed Burn',
            'PBX 9502 (TATB/Kel-F 95/5) - JWL Programmed Burn',
            'LX-04 (HMX/Viton 85/15) - JWL Programmed Burn',
            'LX-10 (HMX/Viton 95/5) - JWL Programmed Burn',
            'LX-14 (HMX/Estane 95.5/4.5) - JWL Programmed Burn',
            'LX-17 (TATB/Kel-F 92.5/7.5) - JWL Programmed Burn',
        ]
    },
    {
        category: 'Crushable Foams & Cellular Absorbers',
        presets: [
            'Alporas Aluminum Foam (400 kg/m³)',
            'Duocel Aluminum Foam (210 kg/m³)',
            'Rigid Polyurethane Foam (FR-3708)',
            'Nomex Honeycomb Core (48 kg/m³)'
        ]
    },
    {
        category: 'Hyperelastic Elastomers & Rubbers',
        presets: [
            'Silicone Rubber (Yeoh)',
            'Natural Rubber (Yeoh)',
            'Fluorosilicone Rubber (Yeoh)',
            'Nitrile Rubber (Mooney-Rivlin)',
            'Chloroprene Rubber (Mooney-Rivlin)'
        ]
    },
    {
        category: 'Tait Water & Hydrodynamic Fluids',
        presets: [
            'Liquid Water (Isentropic Modified Tait)',
            'Liquid Water (Caloric Near-Field Tait)',
            'Liquid Water (Shock Hugoniot Tait)',
            'Seawater (Isentropic Tait, 35 PSU)'
        ]
    },
    {
        category: 'Custom Settings',
        presets: [
            'Custom'
        ]
    }
];

export const MPM_MATERIAL_PRESET_NAMES = MPM_MATERIAL_CATEGORIES.flatMap(cat => cat.presets);
export type MPMMaterialPresetName = string;

export const MPM_MATERIAL_PRESETS: Record<string, MPMMaterialParams> = {
    'Structural Steel (A36)': {
        density: 7850.0, youngs_modulus: 200.0e9, poissons_ratio: 0.26, yield_stress: 250.0e6, hardening_modulus: 1.0e9, failure_strain: 0.25, tensile_failure_stress: 400.0e6,
        jc_A: 286.1e6, jc_B: 500.1e6, jc_n: 0.228, jc_C: 0.022, jc_m: 0.917, jc_d1: 0.4025, jc_d2: 1.107, jc_d3: -1.899, jc_d4: 0.0096, jc_d5: 0.30,
        cs_C: 40.4, cs_P: 5.0,
        weibull_modulus: 32.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0025,
        T_melt: 1793.0, T_room: 293.0, Cp: 486.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental',
        test_method: 'Smooth/Notched Tensile, Torsion & SHPB Dynamic Calibration (Seidt & Gilat 2007)',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 250.0e6,
        category: 'Structural & Military Steels', reference: 'Seidt et al. (2007) / Schwer (2007) ASTM A36 & Cowper-Symonds (1957)'
    },
    'Steel S275': {
        density: 7850.0, youngs_modulus: 210.0e9, poissons_ratio: 0.30, yield_stress: 275.0e6, hardening_modulus: 900.0e6, failure_strain: 0.23, tensile_failure_stress: 430.0e6,
        jc_A: 295.0e6, jc_B: 477.0e6, jc_n: 0.245, jc_C: 0.017, jc_m: 0.95, jc_d1: 0.35, jc_d2: 1.42, jc_d3: -1.92, jc_d4: 0.0082, jc_d5: 0.42,
        cs_C: 40.4, cs_P: 5.0,
        weibull_modulus: 30.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0025,
        T_melt: 1773.0, T_room: 293.0, Cp: 475.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'hybrid',
        test_method: 'EN 10025-2 S275JR Quasi-Static Tensile + SHPB & Notched Triaxiality Calibration',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 275.0e6,
        category: 'Structural & Military Steels', reference: 'BS EN 10025-2 S275JR; Cowper & Symonds (1957); Roth & Mohr (2014) Ductile Fracture Calibration'
    },
    'Steel S355': {
        density: 7850.0, youngs_modulus: 210.0e9, poissons_ratio: 0.30, yield_stress: 365.0e6, hardening_modulus: 1.0e9, failure_strain: 0.22, tensile_failure_stress: 510.0e6,
        jc_A: 365.0e6, jc_B: 510.0e6, jc_n: 0.265, jc_C: 0.015, jc_m: 0.94, jc_d1: 0.25, jc_d2: 1.68, jc_d3: -2.05, jc_d4: 0.0065, jc_d5: 0.48,
        cs_C: 40.4, cs_P: 5.0,
        weibull_modulus: 30.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0025,
        T_melt: 1773.0, T_room: 293.0, Cp: 475.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental',
        test_method: 'JRC Hopkinson Bar (JRC-MHB) High-Rate Tensile & Notched Specimen Triaxiality Calibration',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 365.0e6,
        category: 'Structural & Military Steels', reference: 'Forni, Chiaia & Cadoni, Eng. Struct. 119 (2016) 164-173; Kossakowski, J. Theor. Appl. Mech. 50 (2012)'
    },
    'Steel S460': {
        density: 7850.0, youngs_modulus: 210.0e9, poissons_ratio: 0.33, yield_stress: 499.0e6, hardening_modulus: 1.1e9, failure_strain: 0.19, tensile_failure_stress: 600.0e6,
        jc_A: 499.0e6, jc_B: 382.0e6, jc_n: 0.458, jc_C: 0.0079, jc_m: 0.893, jc_d1: 0.636, jc_d2: 1.936, jc_d3: -2.969, jc_d4: -0.0140, jc_d5: 1.014,
        cs_C: 100.0, cs_P: 5.0,
        weibull_modulus: 28.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0022,
        T_melt: 1800.0, T_room: 293.0, Cp: 452.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental',
        test_method: 'Smooth/Notched Tensile, SHPB & Elevated Temperature Calibration (S460 / Weldox 460E)',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 499.0e6,
        category: 'Structural & Military Steels', reference: 'Borvik et al., Eur. J. Mech. A/Solids 20 (2001) 685-712; Dey et al., Int. J. Impact Eng. 30 (2004) 1005-1038'
    },
    'Steel 1006': {
        density: 7890.0, youngs_modulus: 205.0e9, poissons_ratio: 0.29, yield_stress: 350.0e6, hardening_modulus: 800.0e6, failure_strain: 0.30, tensile_failure_stress: 450.0e6,
        jc_A: 350.0e6, jc_B: 275.0e6, jc_n: 0.36, jc_C: 0.022, jc_m: 1.00, jc_d1: -0.80, jc_d2: 2.10, jc_d3: -0.50, jc_d4: 0.002, jc_d5: 0.61,
        cs_C: 40.4, cs_P: 5.0,
        weibull_modulus: 32.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0025,
        T_melt: 1811.0, T_room: 293.0, Cp: 452.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental',
        test_method: 'Torsion, Hopkinson Bar & Notched Tensile Fracture Tests (Johnson & Cook 1983/1985)',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 350.0e6,
        category: 'Structural & Military Steels', reference: 'Johnson & Cook (1983/1985) Eng. Fract. Mech. 21:31-48'
    },
    'Steel 1020': {
        density: 7870.0, youngs_modulus: 200.0e9, poissons_ratio: 0.29, yield_stress: 333.0e6, hardening_modulus: 900.0e6, failure_strain: 0.28, tensile_failure_stress: 420.0e6,
        jc_A: 333.0e6, jc_B: 427.0e6, jc_n: 0.31, jc_C: 0.0185, jc_m: 1.00, jc_d1: 0.24, jc_d2: 1.85, jc_d3: -1.58, jc_d4: 0.0042, jc_d5: 0.55,
        cs_C: 40.4, cs_P: 5.0,
        weibull_modulus: 30.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0025,
        T_melt: 1790.0, T_room: 293.0, Cp: 486.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'hybrid',
        test_method: 'Quasi-Static Tensile, Taylor Impact & High-Rate SHPB Calibration',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 333.0e6,
        category: 'Structural & Military Steels', reference: 'Rule & Jones, Int. J. Impact Eng. 21 (1998) 609-624; ASM Metals Handbook Vol. 1'
    },
    'AISI 4150 Steel': {
        density: 7850.0, youngs_modulus: 207.0e9, poissons_ratio: 0.285, yield_stress: 850.0e6, hardening_modulus: 1.25e9, failure_strain: 0.18, tensile_failure_stress: 1100.0e6,
        jc_A: 850.0e6, jc_B: 550.0e6, jc_n: 0.28, jc_C: 0.013, jc_m: 1.00, jc_d1: 0.05, jc_d2: 3.44, jc_d3: -2.12, jc_d4: 0.002, jc_d5: 0.61,
        weibull_modulus: 26.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020,
        T_melt: 1785.0, T_room: 293.0, Cp: 477.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental',
        test_method: 'ASTM E8 / Tensile & Split-Hopkinson Pressure Bar (SHPB) Dynamic Calibration',
        solid_model: 'Mie-Grüneisen Shock Reactant',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 850.0e6,
        category: 'Structural & Military Steels', reference: 'MIL-S-11595 / ASTM A29 Cr-Mo Ordnance Steel / ARL-TR-4340'
    },
    'AISI 4150': {
        density: 7850.0, youngs_modulus: 207.0e9, poissons_ratio: 0.285, yield_stress: 850.0e6, hardening_modulus: 1.25e9, failure_strain: 0.18, tensile_failure_stress: 1100.0e6,
        jc_A: 850.0e6, jc_B: 550.0e6, jc_n: 0.28, jc_C: 0.013, jc_m: 1.00, jc_d1: 0.05, jc_d2: 3.44, jc_d3: -2.12, jc_d4: 0.002, jc_d5: 0.61,
        weibull_modulus: 26.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020,
        T_melt: 1785.0, T_room: 293.0, Cp: 477.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental',
        test_method: 'ASTM E8 / Tensile & Split-Hopkinson Pressure Bar (SHPB) Dynamic Calibration',
        solid_model: 'Mie-Grüneisen Shock Reactant',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 850.0e6,
        category: 'Structural & Military Steels', reference: 'MIL-S-11595 / ASTM A29 Cr-Mo Ordnance Steel / ARL-TR-4340'
    },
    'AISI 4340 Steel': {
        density: 7830.0, youngs_modulus: 207.0e9, poissons_ratio: 0.29, yield_stress: 792.0e6, hardening_modulus: 1.2e9, failure_strain: 0.25, tensile_failure_stress: 1000.0e6,
        jc_A: 792.0e6, jc_B: 510.0e6, jc_n: 0.26, jc_C: 0.014, jc_m: 1.03, jc_d1: 0.05, jc_d2: 3.44, jc_d3: -2.12, jc_d4: 0.002, jc_d5: 0.61,
        sg_Y0: 1500.0e6, sg_Ymax: 2500.0e6, sg_beta: 2.0, sg_n: 0.50, sg_bp: 2.06e-11, sg_bT: 3.15e-4,
        weibull_modulus: 28.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020,
        T_melt: 1793.0, T_room: 293.0, Cp: 477.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental',
        test_method: 'Split-Hopkinson Pressure Bar (SHPB), Taylor Anvil & Torsion Hopkinson Tests',
        solid_model: 'Mie-Grüneisen Shock Reactant',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 792.0e6,
        category: 'Structural & Military Steels', reference: 'Johnson & Cook (1983) 7th Int. Symp. Ballistics / Steinberg (1980)'
    },
    'AISI 4340': {
        density: 7830.0, youngs_modulus: 207.0e9, poissons_ratio: 0.29, yield_stress: 792.0e6, hardening_modulus: 1.2e9, failure_strain: 0.25, tensile_failure_stress: 1000.0e6,
        jc_A: 792.0e6, jc_B: 510.0e6, jc_n: 0.26, jc_C: 0.014, jc_m: 1.03, jc_d1: 0.05, jc_d2: 3.44, jc_d3: -2.12, jc_d4: 0.002, jc_d5: 0.61,
        sg_Y0: 1500.0e6, sg_Ymax: 2500.0e6, sg_beta: 2.0, sg_n: 0.50, sg_bp: 2.06e-11, sg_bT: 3.15e-4,
        weibull_modulus: 28.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020,
        T_melt: 1793.0, T_room: 293.0, Cp: 477.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental',
        test_method: 'Split-Hopkinson Pressure Bar (SHPB), Taylor Anvil & Torsion Hopkinson Tests',
        solid_model: 'Mie-Grüneisen Shock Reactant',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 792.0e6,
        category: 'Structural & Military Steels', reference: 'Johnson & Cook (1983) 7th Int. Symp. Ballistics / Steinberg (1980)'
    },
    'Steel 4340': {
        density: 7830.0, youngs_modulus: 207.0e9, poissons_ratio: 0.29, yield_stress: 792.0e6, hardening_modulus: 1.2e9, failure_strain: 0.25, tensile_failure_stress: 1000.0e6,
        jc_A: 792.0e6, jc_B: 510.0e6, jc_n: 0.26, jc_C: 0.014, jc_m: 1.03, jc_d1: 0.05, jc_d2: 3.44, jc_d3: -2.12, jc_d4: 0.002, jc_d5: 0.61,
        sg_Y0: 1500.0e6, sg_Ymax: 2500.0e6, sg_beta: 2.0, sg_n: 0.50, sg_bp: 2.06e-11, sg_bT: 3.15e-4,
        weibull_modulus: 28.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020,
        T_melt: 1793.0, T_room: 293.0, Cp: 477.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental',
        test_method: 'Split-Hopkinson Pressure Bar (SHPB), Taylor Anvil & Torsion Hopkinson Tests',
        solid_model: 'Mie-Grüneisen Shock Reactant',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 792.0e6,
        category: 'Structural & Military Steels', reference: 'Johnson & Cook (1983) 7th Int. Symp. Ballistics / Steinberg (1980)'
    },
    'AISI 4340 (Penetrator Nose / 55-58 HRC)': {
        density: 7850.0, youngs_modulus: 205.0e9, poissons_ratio: 0.29, yield_stress: 1725.0e6, hardening_modulus: 1.8e9, failure_strain: 0.09, tensile_failure_stress: 2025.0e6,
        jc_A: 1725.0e6, jc_B: 680.0e6, jc_n: 0.18, jc_C: 0.014, jc_m: 1.03, jc_d1: 0.015, jc_d2: 1.50, jc_d3: -2.12, jc_d4: 0.002, jc_d5: 0.61,
        weibull_modulus: 22.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0018,
        T_melt: 1793.0, T_room: 293.0, Cp: 477.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental',
        test_method: 'ASTM E8 / High-Hardness Armor Penetrator Nose Specification (55-58 HRC)',
        solid_model: 'Mie-Grüneisen Shock Reactant',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 1725.0e6,
        category: 'Structural & Military Steels', reference: 'MIL-A-12560 / Børvik et al. / Projectile Nose Zone (55-58 HRC)'
    },
    'AISI 4340 (Shell Base / 32-36 HRC)': {
        density: 7850.0, youngs_modulus: 205.0e9, poissons_ratio: 0.29, yield_stress: 900.0e6, hardening_modulus: 1.2e9, failure_strain: 0.165, tensile_failure_stress: 1075.0e6,
        jc_A: 900.0e6, jc_B: 530.0e6, jc_n: 0.26, jc_C: 0.014, jc_m: 1.03, jc_d1: 0.045, jc_d2: 3.20, jc_d3: -2.12, jc_d4: 0.002, jc_d5: 0.61,
        weibull_modulus: 28.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020,
        T_melt: 1793.0, T_room: 293.0, Cp: 477.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental',
        test_method: 'ASTM E8 / Shell Core & Base High-Toughness Heat Treatment (32-36 HRC)',
        solid_model: 'Mie-Grüneisen Shock Reactant',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 900.0e6,
        category: 'Structural & Military Steels', reference: 'MIL-HDBK-5J / Tempered Martensite High-Ductility Core & Base (32-36 HRC)'
    },
    'AISI 4340 (Annealed)': {
        density: 7850.0, youngs_modulus: 205.0e9, poissons_ratio: 0.29, yield_stress: 470.0e6, hardening_modulus: 1.1e9, failure_strain: 0.22, tensile_failure_stress: 745.0e6,
        jc_A: 470.0e6, jc_B: 480.0e6, jc_n: 0.32, jc_C: 0.014, jc_m: 1.03, jc_d1: 0.07, jc_d2: 3.80, jc_d3: -2.12, jc_d4: 0.002, jc_d5: 0.61,
        weibull_modulus: 32.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0022,
        T_melt: 1793.0, T_room: 293.0, Cp: 477.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental',
        test_method: 'ASTM E8 / Spheroidize Annealed Tensile Test (815°C Furnace Cool)',
        solid_model: 'Mie-Grüneisen Shock Reactant',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 470.0e6,
        category: 'Structural & Military Steels', reference: 'ASTM A29 / ASM Handbook Vol. 1 / Annealed (95 HRB / 217 HB)'
    },
    'AISI 4340 (Normalized)': {
        density: 7850.0, youngs_modulus: 205.0e9, poissons_ratio: 0.29, yield_stress: 860.0e6, hardening_modulus: 1.4e9, failure_strain: 0.12, tensile_failure_stress: 1280.0e6,
        jc_A: 860.0e6, jc_B: 580.0e6, jc_n: 0.24, jc_C: 0.014, jc_m: 1.03, jc_d1: 0.035, jc_d2: 2.80, jc_d3: -2.12, jc_d4: 0.002, jc_d5: 0.61,
        weibull_modulus: 27.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020,
        T_melt: 1793.0, T_room: 293.0, Cp: 477.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental',
        test_method: 'ASTM E8 / Air Cool Normalized from 870°C',
        solid_model: 'Mie-Grüneisen Shock Reactant',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 860.0e6,
        category: 'Structural & Military Steels', reference: 'MIL-HDBK-5J / Normalized Condition (38 HRC / 355 HB)'
    },
    'AISI 4340 (Q&T 315°C / 48 HRC)': {
        density: 7850.0, youngs_modulus: 205.0e9, poissons_ratio: 0.29, yield_stress: 1520.0e6, hardening_modulus: 1.5e9, failure_strain: 0.10, tensile_failure_stress: 1750.0e6,
        jc_A: 1520.0e6, jc_B: 620.0e6, jc_n: 0.20, jc_C: 0.014, jc_m: 1.03, jc_d1: 0.02, jc_d2: 2.00, jc_d3: -2.12, jc_d4: 0.002, jc_d5: 0.61,
        weibull_modulus: 24.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020,
        T_melt: 1793.0, T_room: 293.0, Cp: 477.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental',
        test_method: 'ASTM E8 / High-Strength Aircraft & Ordnance Temper (Oil Quenched & Tempered 315°C)',
        solid_model: 'Mie-Grüneisen Shock Reactant',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 1520.0e6,
        category: 'Structural & Military Steels', reference: 'MIL-S-5000 / MIL-HDBK-5J / 48 HRC High Strength'
    },
    'AISI 4340 (Q&T 425°C / 42 HRC)': {
        density: 7850.0, youngs_modulus: 205.0e9, poissons_ratio: 0.29, yield_stress: 1320.0e6, hardening_modulus: 1.35e9, failure_strain: 0.12, tensile_failure_stress: 1450.0e6,
        jc_A: 1320.0e6, jc_B: 570.0e6, jc_n: 0.22, jc_C: 0.014, jc_m: 1.03, jc_d1: 0.03, jc_d2: 2.50, jc_d3: -2.12, jc_d4: 0.002, jc_d5: 0.61,
        weibull_modulus: 26.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020,
        T_melt: 1793.0, T_room: 293.0, Cp: 477.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental',
        test_method: 'ASTM E8 / Intermediate Hardness Temper (Oil Quenched & Tempered 425°C)',
        solid_model: 'Mie-Grüneisen Shock Reactant',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 1320.0e6,
        category: 'Structural & Military Steels', reference: 'MIL-HDBK-5J / 42 HRC Medium-High Strength'
    },
    'AISI 4340 (Q&T 540°C / 36 HRC)': {
        density: 7850.0, youngs_modulus: 205.0e9, poissons_ratio: 0.29, yield_stress: 1100.0e6, hardening_modulus: 1.25e9, failure_strain: 0.15, tensile_failure_stress: 1200.0e6,
        jc_A: 1100.0e6, jc_B: 540.0e6, jc_n: 0.25, jc_C: 0.014, jc_m: 1.03, jc_d1: 0.04, jc_d2: 3.00, jc_d3: -2.12, jc_d4: 0.002, jc_d5: 0.61,
        weibull_modulus: 28.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020,
        T_melt: 1793.0, T_room: 293.0, Cp: 477.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental',
        test_method: 'ASTM E8 / Toughness Optimized Temper (Oil Quenched & Tempered 540°C)',
        solid_model: 'Mie-Grüneisen Shock Reactant',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 1100.0e6,
        category: 'Structural & Military Steels', reference: 'MIL-HDBK-5J / 36 HRC Fatigue & Shock Resistant'
    },
    'AISI 4340 (Q&T 650°C / 27 HRC)': {
        density: 7850.0, youngs_modulus: 205.0e9, poissons_ratio: 0.29, yield_stress: 790.0e6, hardening_modulus: 1.15e9, failure_strain: 0.20, tensile_failure_stress: 950.0e6,
        jc_A: 790.0e6, jc_B: 510.0e6, jc_n: 0.26, jc_C: 0.014, jc_m: 1.03, jc_d1: 0.05, jc_d2: 3.44, jc_d3: -2.12, jc_d4: 0.002, jc_d5: 0.61,
        weibull_modulus: 30.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020,
        T_melt: 1793.0, T_room: 293.0, Cp: 477.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental',
        test_method: 'ASTM E8 / High-Ductility Maximum Energy Absorption Temper (650°C)',
        solid_model: 'Mie-Grüneisen Shock Reactant',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 790.0e6,
        category: 'Structural & Military Steels', reference: 'MIL-HDBK-5J / 27 HRC High Ductility'
    },
    'Krupp E22 Steel': {
        density: 7850.0, youngs_modulus: 208.0e9, poissons_ratio: 0.29, yield_stress: 820.0e6, hardening_modulus: 1.15e9, failure_strain: 0.18, tensile_failure_stress: 1000.0e6,
        jc_A: 820.0e6, jc_B: 520.0e6, jc_n: 0.27, jc_C: 0.013, jc_m: 1.00, jc_d1: 0.05, jc_d2: 3.44, jc_d3: -2.12, jc_d4: 0.002, jc_d5: 0.61,
        weibull_modulus: 26.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020,
        T_melt: 1780.0, T_room: 293.0, Cp: 477.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'hybrid',
        test_method: 'Wartime Firing Trials, Charpy V-Notch Impact & Brinell Hardness Mapping (265-309 HB)',
        solid_model: 'Mie-Grüneisen Shock Reactant',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 820.0e6,
        category: 'Structural & Military Steels', reference: 'Krupp E22 Specification / BIOS Final Report No. 1343 / German RHA (60-80mm)'
    },
    'Krupp E22 Formula': {
        density: 7850.0, youngs_modulus: 208.0e9, poissons_ratio: 0.29, yield_stress: 820.0e6, hardening_modulus: 1.15e9, failure_strain: 0.18, tensile_failure_stress: 1000.0e6,
        jc_A: 820.0e6, jc_B: 520.0e6, jc_n: 0.27, jc_C: 0.013, jc_m: 1.00, jc_d1: 0.05, jc_d2: 3.44, jc_d3: -2.12, jc_d4: 0.002, jc_d5: 0.61,
        weibull_modulus: 26.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020,
        T_melt: 1780.0, T_room: 293.0, Cp: 477.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'hybrid',
        test_method: 'Wartime Firing Trials, Charpy V-Notch Impact & Brinell Hardness Mapping (265-309 HB)',
        solid_model: 'Mie-Grüneisen Shock Reactant',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 820.0e6,
        category: 'Structural & Military Steels', reference: 'Krupp E22 Specification / BIOS Final Report No. 1343 / German RHA (60-80mm)'
    },
    'Krupp E22': {
        density: 7850.0, youngs_modulus: 208.0e9, poissons_ratio: 0.29, yield_stress: 820.0e6, hardening_modulus: 1.15e9, failure_strain: 0.18, tensile_failure_stress: 1000.0e6,
        jc_A: 820.0e6, jc_B: 520.0e6, jc_n: 0.27, jc_C: 0.013, jc_m: 1.00, jc_d1: 0.05, jc_d2: 3.44, jc_d3: -2.12, jc_d4: 0.002, jc_d5: 0.61,
        weibull_modulus: 26.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020,
        T_melt: 1780.0, T_room: 293.0, Cp: 477.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'hybrid',
        test_method: 'Wartime Firing Trials, Charpy V-Notch Impact & Brinell Hardness Mapping (265-309 HB)',
        solid_model: 'Mie-Grüneisen Shock Reactant',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 820.0e6,
        category: 'Structural & Military Steels', reference: 'Krupp E22 Specification / BIOS Final Report No. 1343 / German RHA (60-80mm)'
    },
    'E22 Steel': {
        density: 7850.0, youngs_modulus: 208.0e9, poissons_ratio: 0.29, yield_stress: 820.0e6, hardening_modulus: 1.15e9, failure_strain: 0.18, tensile_failure_stress: 1000.0e6,
        jc_A: 820.0e6, jc_B: 520.0e6, jc_n: 0.27, jc_C: 0.013, jc_m: 1.00, jc_d1: 0.05, jc_d2: 3.44, jc_d3: -2.12, jc_d4: 0.002, jc_d5: 0.61,
        weibull_modulus: 26.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020,
        T_melt: 1780.0, T_room: 293.0, Cp: 477.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'hybrid',
        test_method: 'Wartime Firing Trials, Charpy V-Notch Impact & Brinell Hardness Mapping (265-309 HB)',
        solid_model: 'Mie-Grüneisen Shock Reactant',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 820.0e6,
        category: 'Structural & Military Steels', reference: 'Krupp E22 Specification / BIOS Final Report No. 1343 / German RHA (60-80mm)'
    },
    'E22': {
        density: 7850.0, youngs_modulus: 208.0e9, poissons_ratio: 0.29, yield_stress: 820.0e6, hardening_modulus: 1.15e9, failure_strain: 0.18, tensile_failure_stress: 1000.0e6,
        jc_A: 820.0e6, jc_B: 520.0e6, jc_n: 0.27, jc_C: 0.013, jc_m: 1.00, jc_d1: 0.05, jc_d2: 3.44, jc_d3: -2.12, jc_d4: 0.002, jc_d5: 0.61,
        weibull_modulus: 26.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020,
        T_melt: 1780.0, T_room: 293.0, Cp: 477.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'hybrid',
        test_method: 'Wartime Firing Trials, Charpy V-Notch Impact & Brinell Hardness Mapping (265-309 HB)',
        solid_model: 'Mie-Grüneisen Shock Reactant',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 820.0e6,
        category: 'Structural & Military Steels', reference: 'Krupp E22 Specification / BIOS Final Report No. 1343 / German RHA (60-80mm)'
    },
    'US Class 4 RHA (WWII AXS-488)': {
        density: 7850.0, youngs_modulus: 206.0e9, poissons_ratio: 0.29, yield_stress: 700.0e6, hardening_modulus: 1.10e9, failure_strain: 0.24, tensile_failure_stress: 860.0e6,
        jc_A: 700.0e6, jc_B: 460.0e6, jc_n: 0.28, jc_C: 0.014, jc_m: 1.00, jc_d1: 0.08, jc_d2: 3.80, jc_d3: -2.00, jc_d4: 0.003, jc_d5: 0.61,
        weibull_modulus: 28.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020,
        T_melt: 1780.0, T_room: 293.0, Cp: 477.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental',
        test_method: 'Watertown Arsenal Laboratory WAL 710/542 / AXS-488 Ballistic Firing & Charpy Impact Calibration (220-265 HB / 240 HB Nominal)',
        solid_model: 'Mie-Grüneisen Shock Reactant',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 700.0e6,
        category: 'Structural & Military Steels', reference: 'US Army Ordnance AXS-488 / Watertown Arsenal WAL-710 / US WWII RHA (240 HB)'
    },
    'US RHA (WWII AXS-488)': {
        density: 7850.0, youngs_modulus: 206.0e9, poissons_ratio: 0.29, yield_stress: 700.0e6, hardening_modulus: 1.10e9, failure_strain: 0.24, tensile_failure_stress: 860.0e6,
        jc_A: 700.0e6, jc_B: 460.0e6, jc_n: 0.28, jc_C: 0.014, jc_m: 1.00, jc_d1: 0.08, jc_d2: 3.80, jc_d3: -2.00, jc_d4: 0.003, jc_d5: 0.61,
        weibull_modulus: 28.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020,
        T_melt: 1780.0, T_room: 293.0, Cp: 477.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental',
        test_method: 'Watertown Arsenal Laboratory WAL 710/542 / AXS-488 Ballistic Firing & Charpy Impact Calibration (220-265 HB / 240 HB Nominal)',
        solid_model: 'Mie-Grüneisen Shock Reactant',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 700.0e6,
        category: 'Structural & Military Steels', reference: 'US Army Ordnance AXS-488 / Watertown Arsenal WAL-710 / US WWII RHA (240 HB)'
    },
    'US Class 4 RHA (WWII)': {
        density: 7850.0, youngs_modulus: 206.0e9, poissons_ratio: 0.29, yield_stress: 700.0e6, hardening_modulus: 1.10e9, failure_strain: 0.24, tensile_failure_stress: 860.0e6,
        jc_A: 700.0e6, jc_B: 460.0e6, jc_n: 0.28, jc_C: 0.014, jc_m: 1.00, jc_d1: 0.08, jc_d2: 3.80, jc_d3: -2.00, jc_d4: 0.003, jc_d5: 0.61,
        weibull_modulus: 28.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020,
        T_melt: 1780.0, T_room: 293.0, Cp: 477.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental',
        test_method: 'Watertown Arsenal Laboratory WAL 710/542 / AXS-488 Ballistic Firing & Charpy Impact Calibration (220-265 HB / 240 HB Nominal)',
        solid_model: 'Mie-Grüneisen Shock Reactant',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 700.0e6,
        category: 'Structural & Military Steels', reference: 'US Army Ordnance AXS-488 / Watertown Arsenal WAL-710 / US WWII RHA (240 HB)'
    },
    'US WWII RHA': {
        density: 7850.0, youngs_modulus: 206.0e9, poissons_ratio: 0.29, yield_stress: 700.0e6, hardening_modulus: 1.10e9, failure_strain: 0.24, tensile_failure_stress: 860.0e6,
        jc_A: 700.0e6, jc_B: 460.0e6, jc_n: 0.28, jc_C: 0.014, jc_m: 1.00, jc_d1: 0.08, jc_d2: 3.80, jc_d3: -2.00, jc_d4: 0.003, jc_d5: 0.61,
        weibull_modulus: 28.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020,
        T_melt: 1780.0, T_room: 293.0, Cp: 477.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental',
        test_method: 'Watertown Arsenal Laboratory WAL 710/542 / AXS-488 Ballistic Firing & Charpy Impact Calibration (220-265 HB / 240 HB Nominal)',
        solid_model: 'Mie-Grüneisen Shock Reactant',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 700.0e6,
        category: 'Structural & Military Steels', reference: 'US Army Ordnance AXS-488 / Watertown Arsenal WAL-710 / US WWII RHA (240 HB)'
    },
    'AXS-488 Steel': {
        density: 7850.0, youngs_modulus: 206.0e9, poissons_ratio: 0.29, yield_stress: 700.0e6, hardening_modulus: 1.10e9, failure_strain: 0.24, tensile_failure_stress: 860.0e6,
        jc_A: 700.0e6, jc_B: 460.0e6, jc_n: 0.28, jc_C: 0.014, jc_m: 1.00, jc_d1: 0.08, jc_d2: 3.80, jc_d3: -2.00, jc_d4: 0.003, jc_d5: 0.61,
        weibull_modulus: 28.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020,
        T_melt: 1780.0, T_room: 293.0, Cp: 477.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental',
        test_method: 'Watertown Arsenal Laboratory WAL 710/542 / AXS-488 Ballistic Firing & Charpy Impact Calibration (220-265 HB / 240 HB Nominal)',
        solid_model: 'Mie-Grüneisen Shock Reactant',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 700.0e6,
        category: 'Structural & Military Steels', reference: 'US Army Ordnance AXS-488 / Watertown Arsenal WAL-710 / US WWII RHA (240 HB)'
    },
    'AXS-488': {
        density: 7850.0, youngs_modulus: 206.0e9, poissons_ratio: 0.29, yield_stress: 700.0e6, hardening_modulus: 1.10e9, failure_strain: 0.24, tensile_failure_stress: 860.0e6,
        jc_A: 700.0e6, jc_B: 460.0e6, jc_n: 0.28, jc_C: 0.014, jc_m: 1.00, jc_d1: 0.08, jc_d2: 3.80, jc_d3: -2.00, jc_d4: 0.003, jc_d5: 0.61,
        weibull_modulus: 28.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020,
        T_melt: 1780.0, T_room: 293.0, Cp: 477.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental',
        test_method: 'Watertown Arsenal Laboratory WAL 710/542 / AXS-488 Ballistic Firing & Charpy Impact Calibration (220-265 HB / 240 HB Nominal)',
        solid_model: 'Mie-Grüneisen Shock Reactant',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 700.0e6,
        category: 'Structural & Military Steels', reference: 'US Army Ordnance AXS-488 / Watertown Arsenal WAL-710 / US WWII RHA (240 HB)'
    },
    'US Class 4 RHA': {
        density: 7850.0, youngs_modulus: 206.0e9, poissons_ratio: 0.29, yield_stress: 700.0e6, hardening_modulus: 1.10e9, failure_strain: 0.24, tensile_failure_stress: 860.0e6,
        jc_A: 700.0e6, jc_B: 460.0e6, jc_n: 0.28, jc_C: 0.014, jc_m: 1.00, jc_d1: 0.08, jc_d2: 3.80, jc_d3: -2.00, jc_d4: 0.003, jc_d5: 0.61,
        weibull_modulus: 28.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020,
        T_melt: 1780.0, T_room: 293.0, Cp: 477.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental',
        test_method: 'Watertown Arsenal Laboratory WAL 710/542 / AXS-488 Ballistic Firing & Charpy Impact Calibration (220-265 HB / 240 HB Nominal)',
        solid_model: 'Mie-Grüneisen Shock Reactant',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 700.0e6,
        category: 'Structural & Military Steels', reference: 'US Army Ordnance AXS-488 / Watertown Arsenal WAL-710 / US WWII RHA (240 HB)'
    },
    'Q1N (HY-80 Naval Steel)': {
        density: 7850.0, youngs_modulus: 205.0e9, poissons_ratio: 0.29, yield_stress: 586.0e6, hardening_modulus: 1.1e9, failure_strain: 0.22, tensile_failure_stress: 710.0e6,
        jc_A: 586.0e6, jc_B: 575.0e6, jc_n: 0.24, jc_C: 0.0156, jc_m: 0.98, jc_d1: 0.16, jc_d2: 3.15, jc_d3: -2.05, jc_d4: 0.0018, jc_d5: 0.72,
        weibull_modulus: 30.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0022,
        T_melt: 1773.0, T_room: 293.0, Cp: 470.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental',
        test_method: 'Naval Submarine Pressure Hull Tensile, Charpy V-Notch & SHPB Dynamic Calibration',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 586.0e6,
        category: 'Structural & Military Steels', reference: 'MIL-S-16216J (HY-80 / Q1N); Holmquist (1987); Littlefield et al., Int. J. Impact Eng. 19 (1997)'
    },
    'HY-100 Steel': {
        density: 7850.0, youngs_modulus: 205.0e9, poissons_ratio: 0.29, yield_stress: 724.0e6, hardening_modulus: 1.2e9, failure_strain: 0.20, tensile_failure_stress: 830.0e6,
        jc_A: 724.0e6, jc_B: 605.0e6, jc_n: 0.21, jc_C: 0.0145, jc_m: 0.92, jc_d1: 0.12, jc_d2: 2.95, jc_d3: -2.08, jc_d4: 0.0016, jc_d5: 0.68,
        weibull_modulus: 30.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0022,
        T_melt: 1773.0, T_room: 293.0, Cp: 470.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental',
        test_method: 'SHPB Compression/Tension & Notched Fracture Calibration (MIL-S-16216J HY-100)',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 724.0e6,
        category: 'Structural & Military Steels', reference: 'Durrenberger & Molinari, Exp. Mech. 49 (2009) 303-317; Batra & Kim (1990); MIL-S-16216J'
    },
    'RHA (Rolled Homogeneous Armor)': {
        density: 7850.0, youngs_modulus: 210.0e9, poissons_ratio: 0.30, yield_stress: 940.0e6, hardening_modulus: 1.3e9, failure_strain: 0.18, tensile_failure_stress: 1100.0e6,
        jc_A: 940.0e6, jc_B: 675.0e6, jc_n: 0.235, jc_C: 0.0115, jc_m: 0.96, jc_d1: 0.065, jc_d2: 3.18, jc_d3: -2.18, jc_d4: 0.0018, jc_d5: 0.65,
        weibull_modulus: 28.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020,
        T_melt: 1773.0, T_room: 293.0, Cp: 470.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental',
        test_method: 'SHPB, Plate Impact Hugoniot & Ballistic Perforation Calibration (MIL-A-12560 RHA)',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 940.0e6,
        category: 'Structural & Military Steels', reference: 'Gray et al., AIP Conf. Proc. 309 (1994) 1161-1164; Meyer & Kleponis, ARL-TR-2528 (2001) MIL-A-12560 RHA'
    },
    'AR550': {
        density: 7850.0, youngs_modulus: 210.0e9, poissons_ratio: 0.30, yield_stress: 1500.0e6, hardening_modulus: 1.6e9, failure_strain: 0.92, tensile_failure_stress: 1800.0e6,
        jc_A: 1500.0e6, jc_B: 880.0e6, jc_n: 0.22, jc_C: 0.006, jc_m: 1.00, jc_d1: 0.05, jc_d2: 1.90, jc_d3: -2.35, jc_d4: 0.002, jc_d5: 0.61,
        weibull_modulus: 24.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020,
        T_melt: 1773.0, T_room: 293.0, Cp: 470.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        sg_Y0: 1500.0e6, sg_Ymax: 2500.0e6, sg_beta: 2.5, sg_n: 0.45, sg_bp: 2.06e-11, sg_bT: 3.15e-4,
        provenance: 'hybrid',
        test_method: 'Brinell Hardness 530-570 HBW (55 HRC) / Austenitized 900°C, Water-Quenched & Tempered 160-200°C / NIJ Level III+ (M855/M193)',
        solid_model: 'Mie-Grüneisen Shock Reactant',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 1500.0e6,
        category: 'Structural & Military Steels', reference: 'AR550 / Hardox 550 / NIJ 0101.07 RF1-RF2 (Level III+) Ballistic Armor Steel'
    },
    'AR550 Steel (Q&T 180°C / 550 HBW)': {
        density: 7850.0, youngs_modulus: 210.0e9, poissons_ratio: 0.30, yield_stress: 1500.0e6, hardening_modulus: 1.6e9, failure_strain: 0.92, tensile_failure_stress: 1800.0e6,
        jc_A: 1500.0e6, jc_B: 880.0e6, jc_n: 0.22, jc_C: 0.006, jc_m: 1.00, jc_d1: 0.05, jc_d2: 1.90, jc_d3: -2.35, jc_d4: 0.002, jc_d5: 0.61,
        weibull_modulus: 24.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020,
        T_melt: 1773.0, T_room: 293.0, Cp: 470.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        sg_Y0: 1500.0e6, sg_Ymax: 2500.0e6, sg_beta: 2.5, sg_n: 0.45, sg_bp: 2.06e-11, sg_bT: 3.15e-4,
        provenance: 'hybrid',
        test_method: 'Brinell Hardness 530-570 HBW (55 HRC) / Austenitized 900°C, Water-Quenched & Tempered 160-200°C / NIJ Level III+ (M855/M193)',
        solid_model: 'Mie-Grüneisen Shock Reactant',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 1500.0e6,
        category: 'Structural & Military Steels', reference: 'AR550 / Hardox 550 / NIJ 0101.07 RF1-RF2 (Level III+) Ballistic Armor Steel'
    },
    'AR550 (As-Quenched / 570 HBW)': {
        density: 7850.0, youngs_modulus: 210.0e9, poissons_ratio: 0.30, yield_stress: 1620.0e6, hardening_modulus: 1.75e9, failure_strain: 0.73, tensile_failure_stress: 1950.0e6,
        jc_A: 1620.0e6, jc_B: 920.0e6, jc_n: 0.19, jc_C: 0.005, jc_m: 1.00, jc_d1: 0.03, jc_d2: 1.45, jc_d3: -2.20, jc_d4: 0.002, jc_d5: 0.61,
        weibull_modulus: 21.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0018,
        T_melt: 1773.0, T_room: 293.0, Cp: 470.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        sg_Y0: 1620.0e6, sg_Ymax: 2500.0e6, sg_beta: 2.5, sg_n: 0.45, sg_bp: 2.06e-11, sg_bT: 3.15e-4,
        provenance: 'hybrid',
        test_method: 'Brinell Hardness 560-585 HBW (57 HRC) / Austenitized 900°C, Rapid Water Quench + 150°C Stress-Relief',
        solid_model: 'Mie-Grüneisen Shock Reactant',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 1620.0e6,
        category: 'Structural & Military Steels', reference: 'AR550 Maximum-Hardness Strike Face (570 HBW)'
    },
    'AR550 (Tempered 300°C / 500 HBW)': {
        density: 7850.0, youngs_modulus: 210.0e9, poissons_ratio: 0.30, yield_stress: 1350.0e6, hardening_modulus: 1.45e9, failure_strain: 1.15, tensile_failure_stress: 1620.0e6,
        jc_A: 1350.0e6, jc_B: 840.0e6, jc_n: 0.25, jc_C: 0.007, jc_m: 1.00, jc_d1: 0.065, jc_d2: 2.50, jc_d3: -2.50, jc_d4: 0.002, jc_d5: 0.61,
        weibull_modulus: 26.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020,
        T_melt: 1773.0, T_room: 293.0, Cp: 470.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        sg_Y0: 1350.0e6, sg_Ymax: 2500.0e6, sg_beta: 2.5, sg_n: 0.45, sg_bp: 2.06e-11, sg_bT: 3.15e-4,
        provenance: 'hybrid',
        test_method: 'Brinell Hardness 490-520 HBW (51 HRC) / Austenitized 900°C, Water-Quenched & Tempered 300°C (Multi-Hit Toughness)',
        solid_model: 'Mie-Grüneisen Shock Reactant',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 1350.0e6,
        category: 'Structural & Military Steels', reference: 'AR550 Toughness-Optimized Multi-Hit Temper (300°C)'
    },
    'Armox 500T': {
        density: 7850.0, youngs_modulus: 201.0e9, poissons_ratio: 0.33, yield_stress: 1470.0e6, hardening_modulus: 1.5e9, failure_strain: 0.12, tensile_failure_stress: 1650.0e6,
        jc_A: 1470.0e6, jc_B: 702.0e6, jc_n: 0.199, jc_C: 0.00549, jc_m: 0.811, jc_d1: 0.068, jc_d2: 5.328, jc_d3: -2.554, jc_d4: -0.0044, jc_d5: 0.90,
        weibull_modulus: 25.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020,
        T_melt: 1800.0, T_room: 293.0, Cp: 452.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental',
        test_method: 'Smooth/Notched Tensile, SHPB & 7.62 mm AP Ballistic Perforation Calibration',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 1470.0e6,
        category: 'Structural & Military Steels', reference: 'Iqbal et al., Thin-Walled Struct. 103 (2016) 185-201; Nilsson, FOI-R-1068-SE (2003)'
    },
    'Armox 600T': {
        density: 7850.0, youngs_modulus: 207.0e9, poissons_ratio: 0.33, yield_stress: 1580.0e6, hardening_modulus: 1.8e9, failure_strain: 0.08, tensile_failure_stress: 2000.0e6,
        jc_A: 1580.0e6, jc_B: 958.0e6, jc_n: 0.175, jc_C: 0.00877, jc_m: 0.72, jc_d1: 0.042, jc_d2: 2.65, jc_d3: -2.45, jc_d4: -0.0030, jc_d5: 0.75,
        weibull_modulus: 22.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0018,
        T_melt: 1800.0, T_room: 293.0, Cp: 452.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'hybrid',
        test_method: 'FOI-R-1068-SE Dynamic Tensile Calibration + High-Hardness Martensitic Triaxiality Fracture Fit',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 1580.0e6,
        category: 'Structural & Military Steels', reference: 'Nilsson, FOI-R-1068-SE (2003); Borvik et al., Int. J. Impact Eng. 36 (2009) 426-437'
    },
    'Weldox 700E': {
        density: 7850.0, youngs_modulus: 210.0e9, poissons_ratio: 0.33, yield_stress: 819.0e6, hardening_modulus: 1.2e9, failure_strain: 0.16, tensile_failure_stress: 860.0e6,
        jc_A: 819.0e6, jc_B: 308.0e6, jc_n: 0.64, jc_C: 0.0098, jc_m: 1.00, jc_d1: 0.361, jc_d2: 4.768, jc_d3: -5.107, jc_d4: -0.0013, jc_d5: 1.333,
        weibull_modulus: 28.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020,
        T_melt: 1800.0, T_room: 293.0, Cp: 452.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental',
        test_method: 'Smooth/Notched Tensile, SHPB, Elevated Temperature & 20 mm Projectile Perforation Calibration',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 819.0e6,
        category: 'Structural & Military Steels', reference: 'Dey et al., Int. J. Impact Eng. 30 (2004) 1005-1038'
    },
    'Weldox 900E': {
        density: 7850.0, youngs_modulus: 210.0e9, poissons_ratio: 0.33, yield_stress: 992.0e6, hardening_modulus: 1.4e9, failure_strain: 0.14, tensile_failure_stress: 1050.0e6,
        jc_A: 992.0e6, jc_B: 364.0e6, jc_n: 0.568, jc_C: 0.013, jc_m: 1.00, jc_d1: 0.294, jc_d2: 5.149, jc_d3: -5.583, jc_d4: 0.0023, jc_d5: 0.951,
        weibull_modulus: 26.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020,
        T_melt: 1800.0, T_room: 293.0, Cp: 452.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental',
        test_method: 'Smooth/Notched Tensile, SHPB, Elevated Temperature & 20 mm Projectile Perforation Calibration',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 992.0e6,
        category: 'Structural & Military Steels', reference: 'Dey et al., Int. J. Impact Eng. 30 (2004) 1005-1038'
    },
    'Stainless Steel 304': {
        density: 7900.0, youngs_modulus: 193.0e9, poissons_ratio: 0.29, yield_stress: 310.0e6, hardening_modulus: 1.0e9, failure_strain: 0.40, tensile_failure_stress: 620.0e6,
        jc_A: 310.0e6, jc_B: 1000.0e6, jc_n: 0.65, jc_C: 0.070, jc_m: 1.00, jc_d1: 0.28, jc_d2: 2.45, jc_d3: -1.65, jc_d4: 0.004, jc_d5: 0.85,
        sg_Y0: 340.0e6, sg_Ymax: 2500.0e6, sg_beta: 43.0, sg_n: 0.35, sg_bp: 2.26e-11, sg_bT: 4.55e-4,
        weibull_modulus: 34.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0025,
        T_melt: 1673.0, T_room: 293.0, Cp: 500.0, mg_gamma0: 1.93, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'hybrid',
        test_method: 'SHPB Compression/Tension, Steinberg-Guinan High-Pressure Shock & Austenitic Ductile Fracture Calibration',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 310.0e6,
        category: 'Structural & Military Steels', reference: 'Lee et al., J. Mater. Process. Technol. 176 (2006); Steinberg (1996) UCRL-MA-106439; Zaera et al. (2012)'
    },
    'Stainless Steel 316L': {
        density: 7980.0, youngs_modulus: 193.0e9, poissons_ratio: 0.30, yield_stress: 305.0e6, hardening_modulus: 950.0e6, failure_strain: 0.45, tensile_failure_stress: 580.0e6,
        jc_A: 305.0e6, jc_B: 1161.0e6, jc_n: 0.61, jc_C: 0.010, jc_m: 0.517, jc_d1: 0.25, jc_d2: 4.38, jc_d3: -2.68, jc_d4: 0.003, jc_d5: 0.60,
        weibull_modulus: 34.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0025,
        T_melt: 1673.0, T_room: 293.0, Cp: 500.0, mg_gamma0: 1.93, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental',
        test_method: 'SHPB High-Rate Viscoplasticity & Notched Tensile Triaxiality Fracture Calibration',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 305.0e6,
        category: 'Structural & Military Steels', reference: 'Umbrello et al., Int. J. Mach. Tools Manuf. 47 (2007) 462-470; Follansbee & Kocks, Acta Metall. 36 (1988)'
    },
    'Tool Steel D2': {
        density: 7700.0, youngs_modulus: 210.0e9, poissons_ratio: 0.28, yield_stress: 1620.0e6, hardening_modulus: 2.0e9, failure_strain: 0.10, tensile_failure_stress: 1900.0e6,
        jc_A: 1620.0e6, jc_B: 875.0e6, jc_n: 0.19, jc_C: 0.0085, jc_m: 0.92, jc_d1: 0.018, jc_d2: 1.35, jc_d3: -1.85, jc_d4: 0.0012, jc_d5: 0.45,
        weibull_modulus: 16.0, weibull_scale: 1.0, weibull_ref_volume: 1.0e-7, weibull_corr_length: 0.0012,
        T_melt: 1690.0, T_room: 293.0, Cp: 460.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'hybrid',
        test_method: 'High-Hardness Cold-Work Tool Steel Compression SHPB & Triaxiality Fracture Calibration',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 1620.0e6,
        category: 'Structural & Military Steels', reference: 'Poulachon et al., J. Mater. Process. Technol. (2004); ASM Specialty Handbook: Tool Materials'
    },
    'AP M2 Core Steel (AISI 4063/4068, 62 HRC)': {
        density: 7850.0, youngs_modulus: 210.0e9, poissons_ratio: 0.29, yield_stress: 2150.0e6, hardening_modulus: 2.2e9, failure_strain: 0.05, tensile_failure_stress: 2450.0e6,
        jc_A: 2150.0e6, jc_B: 850.0e6, jc_n: 0.15, jc_C: 0.007, jc_m: 1.00, jc_d1: 0.008, jc_d2: 0.45, jc_d3: -2.20, jc_d4: 0.0015, jc_d5: 0.55,
        sg_Y0: 2150.0e6, sg_Ymax: 3100.0e6, sg_beta: 2.0, sg_n: 0.40, sg_bp: 2.06e-11, sg_bT: 3.15e-4,
        weibull_modulus: 18.0, weibull_scale: 1.0, weibull_ref_volume: 1.0e-7, weibull_corr_length: 0.0012,
        T_melt: 1740.0, T_room: 293.0, Cp: 465.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'hybrid',
        test_method: 'Oil-Quenched & Tempered High-Carbon Mn-Mo Steel (60-64 HRC / 610-650 HB) / 7.62x63 mm AP M2 Penetrator Core',
        solid_model: 'Mie-Grüneisen Shock Reactant',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 2150.0e6,
        category: 'Structural & Military Steels', reference: 'SAE/AISI 4063-4068 Mn-Mo Ordnance Core / Borvik et al. (2009) Int. J. Impact Eng.'
    },
    'AISI 52100 Bearing Steel (62 HRC)': {
        density: 7810.0, youngs_modulus: 210.0e9, poissons_ratio: 0.30, yield_stress: 2100.0e6, hardening_modulus: 2.1e9, failure_strain: 0.045, tensile_failure_stress: 2400.0e6,
        jc_A: 2100.0e6, jc_B: 820.0e6, jc_n: 0.16, jc_C: 0.006, jc_m: 1.00, jc_d1: 0.006, jc_d2: 0.40, jc_d3: -2.20, jc_d4: 0.0015, jc_d5: 0.55,
        sg_Y0: 2100.0e6, sg_Ymax: 3050.0e6, sg_beta: 2.0, sg_n: 0.40, sg_bp: 2.06e-11, sg_bT: 3.15e-4,
        weibull_modulus: 18.0, weibull_scale: 1.0, weibull_ref_volume: 1.0e-7, weibull_corr_length: 0.0012,
        T_melt: 1733.0, T_room: 293.0, Cp: 475.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental',
        test_method: 'High-Carbon Cr-Mo Bearing/Tool Steel (60-64 HRC / 610-650 HB) / SHPB & Ballistic Core Surrogate',
        solid_model: 'Mie-Grüneisen Shock Reactant',
        // Hill48: isotropic (von Mises-equivalent) coefficients - no orthotropy data for this grade
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 2100.0e6,
        category: 'Structural & Military Steels', reference: 'ASTM A295 / AISI 52100 Q&T (62 HRC) / ASM Specialty Handbook'
    },
    'Aluminum 6061-T6': {
        density: 2700.0, youngs_modulus: 68.9e9, poissons_ratio: 0.33, yield_stress: 324.0e6, hardening_modulus: 400.0e6, failure_strain: 0.17, tensile_failure_stress: 310.0e6,
        jc_A: 324.0e6, jc_B: 114.0e6, jc_n: 0.42, jc_C: 0.002, jc_m: 1.34, jc_d1: -0.77, jc_d2: 1.45, jc_d3: -0.47, jc_d4: 0.0, jc_d5: 1.60,
        cs_C: 6500.0, cs_P: 4.0,
        sg_Y0: 290.0e6, sg_Ymax: 680.0e6, sg_beta: 125.0, sg_n: 0.10, sg_bp: 6.52e-11, sg_bT: 6.16e-4,
        weibull_modulus: 28.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020,
        T_melt: 925.0, T_room: 293.0, Cp: 896.0, mg_gamma0: 1.97, mg_c0: 5240.0, mg_s: 1.40,
        provenance: 'experimental',
        test_method: 'SHPB, Notched Tensile Triaxiality & Plate Impact Shock Hugoniot (Lesuer et al. 2001 / Steinberg 1980)',
        category: 'Light Alloys & Refractory Metals', reference: 'Lesuer, Kay & LeBlanc, LLNL UCRL-JC-134118 (2001); Steinberg (1980)'
    },
    'Aluminum 7075-T6': {
        density: 2810.0, youngs_modulus: 71.7e9, poissons_ratio: 0.33, yield_stress: 520.0e6, hardening_modulus: 600.0e6, failure_strain: 0.11, tensile_failure_stress: 570.0e6,
        jc_A: 520.0e6, jc_B: 477.0e6, jc_n: 0.52, jc_C: 0.001, jc_m: 1.61, jc_d1: 0.096, jc_d2: 0.049, jc_d3: -3.465, jc_d4: 0.016, jc_d5: 1.099,
        T_melt: 893.0, T_room: 293.0, Cp: 960.0, mg_gamma0: 2.00, mg_c0: 5200.0, mg_s: 1.39,
        provenance: 'experimental',
        test_method: 'Smooth/Notched Tensile, Torsion & SHPB Dynamic Calibration (Brar et al. 2009)',
        category: 'Light Alloys & Refractory Metals', reference: 'Brar et al., DYMAT (2009) 945-951; Nicholas, Exp. Mech. 21 (1981)'
    },
    'Aluminum 2024-T3': {
        density: 2780.0, youngs_modulus: 73.1e9, poissons_ratio: 0.33, yield_stress: 369.0e6, hardening_modulus: 550.0e6, failure_strain: 0.18, tensile_failure_stress: 485.0e6,
        jc_A: 369.0e6, jc_B: 684.0e6, jc_n: 0.73, jc_C: 0.0083, jc_m: 1.70, jc_d1: 0.13, jc_d2: 0.13, jc_d3: -1.50, jc_d4: 0.011, jc_d5: 0.0,
        T_melt: 775.0, T_room: 293.0, Cp: 875.0, mg_gamma0: 2.00, mg_c0: 5320.0, mg_s: 1.34,
        provenance: 'experimental',
        test_method: 'FAA Turbine Containment SHPB & Notched Tensile Fracture Calibration (Lesuer 2000 / Johnson & Cook 1985)',
        category: 'Light Alloys & Refractory Metals', reference: 'Lesuer, DOT/FAA/AR-00/25 (2000); Johnson & Cook, Eng. Fract. Mech. 21 (1985)'
    },
    'Aluminum 1100-O': {
        density: 2710.0, youngs_modulus: 69.0e9, poissons_ratio: 0.33, yield_stress: 49.0e6, hardening_modulus: 200.0e6, failure_strain: 0.35, tensile_failure_stress: 90.0e6,
        jc_A: 49.0e6, jc_B: 157.0e6, jc_n: 0.167, jc_C: 0.0075, jc_m: 1.70, jc_d1: 0.071, jc_d2: 1.248, jc_d3: -1.142, jc_d4: 0.147, jc_d5: 0.0,
        T_melt: 933.0, T_room: 293.0, Cp: 904.0, mg_gamma0: 1.97, mg_c0: 5386.0, mg_s: 1.339,
        provenance: 'experimental',
        test_method: 'Torsion, SHPB & Projectile Perforation Calibration (Iqbal et al. 2010 / Steinberg 1996)',
        category: 'Light Alloys & Refractory Metals', reference: 'Iqbal et al., Int. J. Impact Eng. 37 (2010) 185-195; Steinberg, UCRL-MA-106439 (1996)'
    },
    'Aluminum 5083-H116': {
        density: 2660.0, youngs_modulus: 70.3e9, poissons_ratio: 0.33, yield_stress: 167.0e6, hardening_modulus: 350.0e6, failure_strain: 0.16, tensile_failure_stress: 315.0e6,
        jc_A: 167.0e6, jc_B: 596.0e6, jc_n: 0.551, jc_C: 0.001, jc_m: 0.859, jc_d1: 0.0261, jc_d2: 0.263, jc_d3: -0.349, jc_d4: 0.147, jc_d5: 1.68,
        cs_C: 6500.0, cs_P: 4.0,
        T_melt: 893.0, T_room: 293.0, Cp: 910.0, mg_gamma0: 1.97, mg_c0: 5240.0, mg_s: 1.40,
        provenance: 'experimental',
        test_method: 'Smooth/Notched Axisymmetric Tensile, SHPB & Elevated-Temperature Calibration (Clausen et al. 2004)',
        category: 'Light Alloys & Refractory Metals', reference: 'Clausen, Borvik, Hopperstad & Benallal, Int. J. Impact Eng. 30 (2004) 1197-1229'
    },
    'Copper (OFHC)': {
        density: 8960.0, youngs_modulus: 124.0e9, poissons_ratio: 0.34, yield_stress: 90.0e6, hardening_modulus: 292.0e6, failure_strain: 0.54, tensile_failure_stress: 230.0e6,
        jc_A: 90.0e6, jc_B: 292.0e6, jc_n: 0.31, jc_C: 0.025, jc_m: 1.09, jc_d1: 0.54, jc_d2: 4.89, jc_d3: -3.03, jc_d4: 0.014, jc_d5: 1.12,
        T_melt: 1356.0, T_room: 293.0, Cp: 383.0, mg_gamma0: 2.02, mg_c0: 3940.0, mg_s: 1.49,
        sg_Y0: 120.0e6, sg_Ymax: 640.0e6, sg_beta: 36.0, sg_n: 0.45, sg_bp: 2.83e-11, sg_bT: 3.77e-4,
        provenance: 'experimental',
        test_method: 'Torsion, SHPB, Taylor Anvil & Notched Tensile Fracture Tests (Johnson & Cook 1983/1985)',
        category: 'Light Alloys & Refractory Metals', reference: 'Johnson & Cook (1983/1985) / Steinberg-Cochran-Guinan (1980)'
    },
    'Copper (C11000)': {
        density: 8890.0, youngs_modulus: 117.0e9, poissons_ratio: 0.34, yield_stress: 70.0e6, hardening_modulus: 280.0e6, failure_strain: 0.45, tensile_failure_stress: 220.0e6,
        jc_A: 70.0e6, jc_B: 280.0e6, jc_n: 0.30, jc_C: 0.020, jc_m: 1.00, jc_d1: 0.50, jc_d2: 4.50, jc_d3: -2.95, jc_d4: 0.014, jc_d5: 1.12,
        T_melt: 1356.0, T_room: 293.0, Cp: 385.0, mg_gamma0: 2.02, mg_c0: 3940.0, mg_s: 1.49,
        provenance: 'hybrid',
        test_method: 'CDA C11000 Tensile Specification + Electrolytic Copper SHPB & Triaxiality Calibration',
        category: 'Light Alloys & Refractory Metals', reference: 'Copper Development Association (CDA) C11000; Tanner et al. (1999) Copper Plasticity'
    },
    'Brass 260 (Cartridge Brass)': {
        density: 8530.0, youngs_modulus: 110.0e9, poissons_ratio: 0.37, yield_stress: 112.0e6, hardening_modulus: 500.0e6, failure_strain: 0.50, tensile_failure_stress: 315.0e6,
        jc_A: 112.0e6, jc_B: 505.0e6, jc_n: 0.42, jc_C: 0.009, jc_m: 1.68, jc_d1: 0.54, jc_d2: 4.89, jc_d3: -3.03, jc_d4: 0.014, jc_d5: 1.12,
        T_melt: 1189.0, T_room: 293.0, Cp: 377.0, mg_gamma0: 2.04, mg_c0: 3830.0, mg_s: 1.43,
        provenance: 'experimental',
        test_method: 'Torsion, SHPB & Taylor Impact Calibration (Johnson & Cook 1983)',
        category: 'Light Alloys & Refractory Metals', reference: 'Johnson & Cook (1983) 7th Int. Symp. Ballistics (70-30 Cartridge Brass)'
    },
    'Bronze (C93200)': {
        density: 8930.0, youngs_modulus: 100.0e9, poissons_ratio: 0.34, yield_stress: 140.0e6, hardening_modulus: 400.0e6, failure_strain: 0.20, tensile_failure_stress: 240.0e6,
        jc_A: 140.0e6, jc_B: 400.0e6, jc_n: 0.35, jc_C: 0.010, jc_m: 1.00, T_melt: 1273.0, T_room: 293.0, Cp: 377.0, mg_gamma0: 2.00, mg_c0: 3800.0, mg_s: 1.45,
        provenance: 'hybrid',
        test_method: 'ASM Vol. 2 Bearing Bronze Quasi-Static Tensile + Copper-Tin Shock Hugoniot',
        category: 'Light Alloys & Refractory Metals', reference: 'ASM Metals Handbook Vol. 2 (SAE 660 / C93200 Bearing Bronze)'
    },
    'Titanium Ti-6Al-4V': {
        density: 4430.0, youngs_modulus: 113.8e9, poissons_ratio: 0.342, yield_stress: 1098.0e6, hardening_modulus: 1092.0e6, failure_strain: 0.14, tensile_failure_stress: 1170.0e6,
        jc_A: 1098.0e6, jc_B: 1092.0e6, jc_n: 0.93, jc_C: 0.014, jc_m: 1.10, jc_d1: -0.09, jc_d2: 0.25, jc_d3: -0.50, jc_d4: 0.014, jc_d5: 3.87,
        T_melt: 1878.0, T_room: 293.0, Cp: 526.0, mg_gamma0: 1.23, mg_c0: 5130.0, mg_s: 1.028,
        sg_Y0: 1330.0e6, sg_Ymax: 2120.0e6, sg_beta: 12.0, sg_n: 0.10, sg_bp: 1.15e-11, sg_bT: 6.44e-4,
        provenance: 'experimental',
        test_method: 'SHPB, Ballistic Fan-Blade Containment & Notched Tensile Triaxiality Calibration (Lesuer 2000 / Kay 2003)',
        category: 'Light Alloys & Refractory Metals', reference: 'Kay LLNL UCRL-ID-146715 / Lesuer (2000) / Steinberg (1980)'
    },
    'Titanium CP (Grade 2)': {
        density: 4510.0, youngs_modulus: 105.0e9, poissons_ratio: 0.34, yield_stress: 285.0e6, hardening_modulus: 500.0e6, failure_strain: 0.20, tensile_failure_stress: 345.0e6,
        jc_A: 285.0e6, jc_B: 505.0e6, jc_n: 0.43, jc_C: 0.022, jc_m: 0.85, jc_d1: 0.25, jc_d2: 1.80, jc_d3: -1.45, jc_d4: 0.012, jc_d5: 1.50,
        T_melt: 1933.0, T_room: 293.0, Cp: 523.0, mg_gamma0: 1.23, mg_c0: 5130.0, mg_s: 1.028,
        provenance: 'experimental',
        test_method: 'SHPB Compression/Tension & Elevated-Temperature Dynamic Calibration',
        category: 'Light Alloys & Refractory Metals', reference: 'Nemat-Nasser et al., Acta Mater. 47 (1999) 3705-3720; TIMET CP Ti Grade 2'
    },
    'Tantalum (Pure)': {
        density: 16650.0, youngs_modulus: 186.0e9, poissons_ratio: 0.34, yield_stress: 175.0e6, hardening_modulus: 540.0e6, failure_strain: 0.40, tensile_failure_stress: 205.0e6,
        jc_A: 175.0e6, jc_B: 540.0e6, jc_n: 0.32, jc_C: 0.045, jc_m: 0.50, T_melt: 3290.0, T_room: 293.0, Cp: 140.0, mg_gamma0: 1.60, mg_c0: 3410.0, mg_s: 1.20,
        sg_Y0: 770.0e6, sg_Ymax: 1100.0e6, sg_beta: 10.0, sg_n: 0.10, sg_bp: 1.45e-11, sg_bT: 1.30e-4,
        provenance: 'experimental',
        test_method: 'SHPB High-Rate Compression, Taylor Cylinder & Plate Impact Shock Hugoniot',
        category: 'Light Alloys & Refractory Metals', reference: 'Chen & Gray, Metall. Mater. Trans. A 27 (1996); Meyers et al. (1995); Steinberg (1980)'
    },
    'Tungsten (Pure)': {
        density: 19300.0, youngs_modulus: 411.0e9, poissons_ratio: 0.28, yield_stress: 1500.0e6, hardening_modulus: 800.0e6, failure_strain: 0.05, tensile_failure_stress: 1700.0e6,
        jc_A: 1500.0e6, jc_B: 500.0e6, jc_n: 0.25, jc_C: 0.016, jc_m: 1.00, jc_d1: 0.0, jc_d2: 0.33, jc_d3: -1.50, jc_d4: 0.0, jc_d5: 0.0,
        T_melt: 3695.0, T_room: 293.0, Cp: 134.0, mg_gamma0: 1.67, mg_c0: 4030.0, mg_s: 1.237,
        sg_Y0: 2200.0e6, sg_Ymax: 4000.0e6, sg_beta: 7.7, sg_n: 0.13, sg_bp: 9.38e-12, sg_bT: 1.38e-4,
        provenance: 'experimental',
        test_method: 'SHPB, Taylor Anvil & LASL Shock Hugoniot Calibration',
        category: 'Light Alloys & Refractory Metals', reference: 'Johnson & Holmquist (1988) / Marsh LASL (1980) / Steinberg (1980)'
    },
    'Tungsten Heavy Alloy (W-Ni-Fe)': {
        density: 17600.0, youngs_modulus: 360.0e9, poissons_ratio: 0.29, yield_stress: 1506.0e6, hardening_modulus: 700.0e6, failure_strain: 0.15, tensile_failure_stress: 1650.0e6,
        jc_A: 1506.0e6, jc_B: 177.0e6, jc_n: 0.12, jc_C: 0.016, jc_m: 1.00, jc_d1: 0.0, jc_d2: 0.33, jc_d3: -1.50, jc_d4: 0.0, jc_d5: 0.0,
        T_melt: 1750.0, T_room: 293.0, Cp: 150.0, mg_gamma0: 1.67, mg_c0: 3900.0, mg_s: 1.25,
        provenance: 'experimental',
        test_method: 'Torsion, SHPB & Long-Rod Penetrator Impact Calibration (Johnson & Cook 1983; Coates & Ramesh 1998)',
        category: 'Light Alloys & Refractory Metals', reference: 'Johnson & Cook (1983) 7th Int. Symp. Ballistics; Coates & Ramesh, Mater. Sci. Eng. A 245 (1998)'
    },
    'Depleted Uranium (DU-0.75Ti)': {
        density: 18600.0, youngs_modulus: 172.0e9, poissons_ratio: 0.23, yield_stress: 1079.0e6, hardening_modulus: 600.0e6, failure_strain: 0.22, tensile_failure_stress: 1300.0e6,
        jc_A: 1079.0e6, jc_B: 1120.0e6, jc_n: 0.25, jc_C: 0.007, jc_m: 1.00, jc_d1: 0.05, jc_d2: 1.20, jc_d3: -1.50, jc_d4: 0.0, jc_d5: 0.0,
        T_melt: 1405.0, T_room: 293.0, Cp: 116.0, mg_gamma0: 2.32, mg_c0: 2490.0, mg_s: 1.54,
        provenance: 'experimental',
        test_method: 'SHPB, Torsion & Taylor Cylinder Impact Calibration (Johnson & Cook 1983)',
        category: 'Light Alloys & Refractory Metals', reference: 'Johnson & Cook (1983) 7th Int. Symp. Ballistics; Armstrong et al., J. Phys. IV (1997)'
    },
    'Lead (Chemical Pure)': {
        density: 11340.0, youngs_modulus: 16.0e9, poissons_ratio: 0.44, yield_stress: 12.0e6, hardening_modulus: 50.0e6, failure_strain: 0.0, tensile_failure_stress: 18.0e6,
        jc_A: 12.0e6, jc_B: 45.0e6, jc_n: 0.50, jc_C: 0.010, jc_m: 1.00, T_melt: 600.6, T_room: 293.0, Cp: 129.0, mg_gamma0: 2.74, mg_c0: 2050.0, mg_s: 1.46,
        provenance: 'experimental',
        test_method: 'Plate Impact Shock Hugoniot & Dynamic Compression (Steinberg 1996 / Marsh 1980)',
        category: 'Light Alloys & Refractory Metals', reference: 'Steinberg, LLNL Report UCRL-MA-106439 (1996); Marsh LASL (1980)'
    },
    'Lead-Antimony (PbSb10 / Ball Core)': {
        density: 10660.0, youngs_modulus: 16.0e9, poissons_ratio: 0.42, yield_stress: 24.0e6, hardening_modulus: 300.0e6, failure_strain: 1.00, tensile_failure_stress: 36.0e6,
        jc_A: 24.0e6, jc_B: 300.0e6, jc_n: 1.00, jc_C: 0.100, jc_m: 1.00, jc_d1: 0.25, jc_d2: 1.50, jc_d3: -1.50, jc_d4: 0.0, jc_d5: 0.0,
        T_melt: 760.0, T_room: 293.0, Cp: 124.0, mg_gamma0: 2.74, mg_c0: 2050.0, mg_s: 1.46,
        provenance: 'experimental',
        test_method: 'Vickers Hardness (HV 13), Tensile & Rate-Dependent Compression (Borvik et al. 2009 / Prengaman 1995)',
        category: 'Light Alloys & Refractory Metals', reference: 'Borvik, Dey & Clausen, Int. J. Impact Eng. 36 (2009) 948-964 (Table 8 & 10)'
    },
    'Lead Alloy (.22 LR Match / ~1-2% Sb)': {
        // Generic low-antimony rimfire bullet lead. Constants are ENGINEERING ESTIMATES (provenance 'hybrid'),
        // not fitted to a specific alloy: pure-lead hardening (A=12, B=45, n=0.5) raised modestly for ~1-2% Sb
        // (Tabor flow stress ~ HV*9.81/3 ~ 26 MPa at 8% strain for HV ~ 8 -> A + B*0.08^0.5 ~ 28 MPa).
        // Rate term C=0.05 (lead is rate-sensitive at T/Tm ~ 0.5) gives x1.6 at 1e5 1/s vs reference 1 1/s.
        // T_melt = alloy liquidus (~595 K for ~1-2% Sb; Pb-Sb eutectic solidus is 525 K). Density from rule of mixtures.
        // Damage (jc_d1..d3) is NOT calibrated for this alloy: kept at the existing lead-antimony preset values.
        density: 11290.0, youngs_modulus: 16.0e9, poissons_ratio: 0.42, yield_stress: 15.0e6, hardening_modulus: 45.0e6, failure_strain: 1.00, tensile_failure_stress: 28.0e6,
        jc_A: 15.0e6, jc_B: 45.0e6, jc_n: 0.50, jc_C: 0.050, jc_m: 1.00, jc_d1: 0.25, jc_d2: 1.50, jc_d3: -1.50, jc_d4: 0.0, jc_d5: 0.0,
        T_melt: 595.0, T_room: 293.0, Cp: 130.0, mg_gamma0: 2.74, mg_c0: 2050.0, mg_s: 1.46,
        provenance: 'hybrid',
        test_method: 'Engineering estimate: Tabor hardness-to-flow-stress scaling (HV ~ 8) on the pure-lead preset; no alloy-specific test data',
        category: 'Light Alloys & Refractory Metals', reference: 'Rule-of-mixtures density; Pb-Sb phase diagram (liquidus/solidus); pure-lead constants from Steinberg UCRL-MA-106439 (1996)'
    },
    'Nickel 200': {
        density: 8890.0, youngs_modulus: 207.0e9, poissons_ratio: 0.31, yield_stress: 163.0e6, hardening_modulus: 600.0e6, failure_strain: 1.40, tensile_failure_stress: 462.0e6,
        jc_A: 163.0e6, jc_B: 648.0e6, jc_n: 0.33, jc_C: 0.006, jc_m: 1.44, T_melt: 1726.0, T_room: 293.0, Cp: 456.0, mg_gamma0: 1.93, mg_c0: 4600.0, mg_s: 1.44,
        provenance: 'experimental',
        test_method: 'Torsion, SHPB & Taylor Cylinder Impact Calibration (Johnson & Cook 1983)',
        category: 'Light Alloys & Refractory Metals', reference: 'Johnson & Cook (1983) 7th Int. Symp. Ballistics; Special Metals Nickel 200'
    },
    'Inconel 718': {
        density: 8190.0, youngs_modulus: 205.0e9, poissons_ratio: 0.29, yield_stress: 1241.0e6, hardening_modulus: 1200.0e6, failure_strain: 0.15, tensile_failure_stress: 1375.0e6,
        jc_A: 1241.0e6, jc_B: 622.0e6, jc_n: 0.6522, jc_C: 0.0134, jc_m: 1.30, jc_d1: 0.11, jc_d2: 0.75, jc_d3: -1.45, jc_d4: 0.04, jc_d5: 0.89,
        T_melt: 1609.0, T_room: 293.0, Cp: 435.0, mg_gamma0: 1.90, mg_c0: 4500.0, mg_s: 1.40,
        provenance: 'experimental',
        test_method: 'SHPB High-Rate Viscoplasticity & Ballistic Impact Containment Calibration (Pereira & Lerch 2001 / Erice et al. 2018)',
        category: 'Light Alloys & Refractory Metals', reference: 'Pereira & Lerch, Int. J. Impact Eng. 25 (2001) 715-733; Erice et al., Int. J. Impact Eng. 115 (2018)'
    },
    'Beryllium (S-200F)': {
        density: 1850.0, youngs_modulus: 287.0e9, poissons_ratio: 0.07, yield_stress: 345.0e6, hardening_modulus: 400.0e6, failure_strain: 0.03, tensile_failure_stress: 470.0e6,
        jc_A: 345.0e6, jc_B: 200.0e6, jc_n: 0.30, jc_C: 0.010, jc_m: 1.00, T_melt: 1560.0, T_room: 293.0, Cp: 1825.0, mg_gamma0: 1.18, mg_c0: 7990.0, mg_s: 1.124,
        provenance: 'experimental',
        test_method: 'Plate Impact Shock Hugoniot & Dynamic Compression (Steinberg 1996 / Marsh 1980)',
        category: 'Light Alloys & Refractory Metals', reference: 'Steinberg, LLNL Report UCRL-MA-106439 (1996)'
    },

    // ---------------------------------------------------------
    // 3. Concrete & Masonry Strength Grades
    // ---------------------------------------------------------
    'Normal-Strength Concrete C20/25 (20 MPa)': {
        density: 2300.0, youngs_modulus: 30.0e9, poissons_ratio: 0.20, yield_stress: 20.0e6, hardening_modulus: 200.0e6, failure_strain: 0.0035, erosion_strain: 0.10, tensile_failure_stress: 2.2e6,
        fc: 20.0e6, ft: 2.2e6, G_f: 75.0, moisture_content: 0.04, dif_cap_compression: 2.5, dif_cap_tension: 5.0,
        rht_A: 1.60, rht_N: 0.61, rht_B: 0.70, rht_M: 0.80, rht_Q0: 0.68, rht_BQ: 0.0105, rht_D1: 0.04, rht_D2: 1.0, rht_p_crush: 6.67e6, rht_p_lock: 6.0e9, rht_alpha0: 1.28, rht_n_comp: 3.0, rht_betac: 0.032, rht_deltat: 0.036, rht_f_el_c: 0.53,
        kc_auto_generate: true, kc_a0: 6.67e6, kc_a1: 0.45, kc_a2: 7.50e-9, kc_a0y: 3.00e6, kc_a1y: 0.45, kc_a2y: 7.50e-9, kc_a1r: 0.75, kc_a2r: 1.00e-8, kc_b1: 1.60, kc_omega: 0.50,
        cscm_alpha: 7.0e6, cscm_theta: 0.38, cscm_lambda: 5.0e6, cscm_beta: 1.5e-8, cscm_R: 4.0, cscm_X0: 60.0e6, cscm_W: 0.05, cscm_D1: 2.5e-9, cscm_D2: 1.0,
        jc_A: 20.0e6, jc_B: 150.0e6, jc_n: 0.40, jc_C: 0.005, jc_m: 1.00, T_melt: 1500.0, T_room: 293.0, Cp: 900.0, mg_gamma0: 1.00, mg_c0: 3000.0, mg_s: 1.20,
        // Drucker-Prager / Mohr-Coulomb strength derived from UCS = fc and phi = 35 deg
        dp_friction_angle: 35.0, dp_cohesion: 5.21e6, dp_dilatancy_angle: 15.0, dp_tensile_cutoff: 2.2e6, provenance: 'hybrid',
        test_method: 'EN 12390 Cylinder Compression + RHT/K&C/CSCM Strength-Scaled Triaxial & P-Alpha Compaction',
        // CDP: derived from this grade's fc, ft, G_f (same convention as the C30 CDP preset); l_ch = 0.05 m reference
        cdp_f_t0: 2.2e6, cdp_f_c0: 20.0e6, cdp_g_f: 75.0, cdp_l_ch: 0.05,
        category: 'Concrete & Masonry Strength Grades', reference: 'Eurocode 2 EN 1992-1-1 / Riedel-Hiermaier-Thoma (RHT) Model'
    },
    'Standard Structural Concrete C30/37 (30 MPa)': {
        density: 2350.0, youngs_modulus: 33.0e9, poissons_ratio: 0.20, yield_stress: 30.0e6, hardening_modulus: 250.0e6, failure_strain: 0.0035, erosion_strain: 0.10, tensile_failure_stress: 2.9e6,
        fc: 30.0e6, ft: 2.9e6, G_f: 90.0, moisture_content: 0.04, dif_cap_compression: 2.5, dif_cap_tension: 5.0,
        rht_A: 1.60, rht_N: 0.61, rht_B: 0.70, rht_M: 0.80, rht_Q0: 0.68, rht_BQ: 0.0105, rht_D1: 0.04, rht_D2: 1.0, rht_p_crush: 10.0e6, rht_p_lock: 6.0e9, rht_alpha0: 1.25, rht_n_comp: 3.0, rht_betac: 0.032, rht_deltat: 0.036, rht_f_el_c: 0.53,
        kc_auto_generate: true, kc_a0: 10.0e6, kc_a1: 0.45, kc_a2: 5.00e-9, kc_a0y: 4.50e6, kc_a1y: 0.45, kc_a2y: 5.00e-9, kc_a1r: 0.75, kc_a2r: 6.67e-9, kc_b1: 1.60, kc_omega: 0.50,
        cscm_alpha: 10.5e6, cscm_theta: 0.40, cscm_lambda: 7.0e6, cscm_beta: 1.5e-8, cscm_R: 4.0, cscm_X0: 85.0e6, cscm_W: 0.05, cscm_D1: 2.5e-9, cscm_D2: 1.0,
        jc_A: 30.0e6, jc_B: 180.0e6, jc_n: 0.40, jc_C: 0.005, jc_m: 1.00, T_melt: 1500.0, T_room: 293.0, Cp: 900.0, mg_gamma0: 1.00, mg_c0: 3100.0, mg_s: 1.25,
        // Drucker-Prager / Mohr-Coulomb strength derived from UCS = fc and phi = 35 deg
        dp_friction_angle: 35.0, dp_cohesion: 7.81e6, dp_dilatancy_angle: 15.0, dp_tensile_cutoff: 2.9e6, provenance: 'hybrid',
        test_method: 'EN 12390 Cylinder Compression + RHT/K&C/CSCM Triaxial & P-Alpha Compaction Calibration',
        // CDP: derived from this grade's fc, ft, G_f (same convention as the C30 CDP preset); l_ch = 0.05 m reference
        cdp_f_t0: 2.9e6, cdp_f_c0: 30.0e6, cdp_g_f: 90.0, cdp_l_ch: 0.05,
        category: 'Concrete & Masonry Strength Grades', reference: 'Eurocode 2 C30/37 Standard / Riedel et al. (1999) RHT Benchmark'
    },
    'High-Strength Concrete C50/60 (50 MPa)': {
        density: 2400.0, youngs_modulus: 37.0e9, poissons_ratio: 0.20, yield_stress: 50.0e6, hardening_modulus: 350.0e6, failure_strain: 0.0032, erosion_strain: 0.10, tensile_failure_stress: 4.1e6,
        fc: 50.0e6, ft: 4.1e6, G_f: 120.0, moisture_content: 0.04, dif_cap_compression: 2.5, dif_cap_tension: 5.0,
        rht_A: 1.60, rht_N: 0.61, rht_B: 0.70, rht_M: 0.80, rht_Q0: 0.68, rht_BQ: 0.0105, rht_D1: 0.04, rht_D2: 1.0, rht_p_crush: 16.67e6, rht_p_lock: 6.0e9, rht_alpha0: 1.20, rht_n_comp: 3.0, rht_betac: 0.032, rht_deltat: 0.036, rht_f_el_c: 0.55,
        kc_auto_generate: true, kc_a0: 16.67e6, kc_a1: 0.45, kc_a2: 3.00e-9, kc_a0y: 7.50e6, kc_a1y: 0.45, kc_a2y: 3.00e-9, kc_a1r: 0.75, kc_a2r: 4.00e-9, kc_b1: 1.60, kc_omega: 0.50,
        cscm_alpha: 17.5e6, cscm_theta: 0.42, cscm_lambda: 12.0e6, cscm_beta: 1.5e-8, cscm_R: 4.0, cscm_X0: 140.0e6, cscm_W: 0.05, cscm_D1: 2.5e-9, cscm_D2: 1.0,
        jc_A: 50.0e6, jc_B: 220.0e6, jc_n: 0.38, jc_C: 0.005, jc_m: 1.00, T_melt: 1500.0, T_room: 293.0, Cp: 900.0, mg_gamma0: 1.00, mg_c0: 3300.0, mg_s: 1.30,
        // Drucker-Prager / Mohr-Coulomb strength derived from UCS = fc and phi = 35 deg
        dp_friction_angle: 35.0, dp_cohesion: 1.30e7, dp_dilatancy_angle: 15.0, dp_tensile_cutoff: 4.1e6, provenance: 'hybrid',
        test_method: 'Triaxial Compression, SHPB Spall & RHT/K&C High-Strength Concrete Calibration',
        // CDP: derived from this grade's fc, ft, G_f (same convention as the C30 CDP preset); l_ch = 0.05 m reference
        cdp_f_t0: 4.1e6, cdp_f_c0: 50.0e6, cdp_g_f: 120.0, cdp_l_ch: 0.05,
        category: 'Concrete & Masonry Strength Grades', reference: 'Riedel et al., Int. J. Impact Eng. 23 (1999) 771-782'
    },
    'Ultra-High Performance Concrete C100/115 (100 MPa)': {
        density: 2500.0, youngs_modulus: 45.0e9, poissons_ratio: 0.20, yield_stress: 100.0e6, hardening_modulus: 500.0e6, failure_strain: 0.0030, erosion_strain: 0.12, tensile_failure_stress: 7.0e6,
        fc: 100.0e6, ft: 7.0e6, G_f: 180.0, moisture_content: 0.02, dif_cap_compression: 2.5, dif_cap_tension: 5.0,
        rht_A: 1.65, rht_N: 0.60, rht_B: 0.75, rht_M: 0.80, rht_Q0: 0.70, rht_BQ: 0.0105, rht_D1: 0.035, rht_D2: 1.0, rht_p_crush: 33.33e6, rht_p_lock: 7.0e9, rht_alpha0: 1.12, rht_n_comp: 3.0, rht_betac: 0.030, rht_deltat: 0.034, rht_f_el_c: 0.58,
        kc_auto_generate: true, kc_a0: 33.33e6, kc_a1: 0.45, kc_a2: 1.50e-9, kc_a0y: 15.0e6, kc_a1y: 0.45, kc_a2y: 1.50e-9, kc_a1r: 0.75, kc_a2r: 2.00e-9, kc_b1: 1.60, kc_omega: 0.50,
        cscm_alpha: 35.0e6, cscm_theta: 0.45, cscm_lambda: 24.0e6, cscm_beta: 1.5e-8, cscm_R: 4.0, cscm_X0: 280.0e6, cscm_W: 0.04, cscm_D1: 2.5e-9, cscm_D2: 1.0,
        jc_A: 100.0e6, jc_B: 300.0e6, jc_n: 0.35, jc_C: 0.006, jc_m: 1.00, T_melt: 1500.0, T_room: 293.0, Cp: 950.0, mg_gamma0: 1.10, mg_c0: 3600.0, mg_s: 1.35,
        // Drucker-Prager / Mohr-Coulomb strength derived from UCS = fc and phi = 35 deg
        dp_friction_angle: 35.0, dp_cohesion: 2.60e7, dp_dilatancy_angle: 15.0, dp_tensile_cutoff: 7.0e6, provenance: 'hybrid',
        test_method: 'High-Confinement Triaxial Cell & Edge-on Impact Spall Calibration (Forquin et al. 2010)',
        // CDP: derived from this grade's fc, ft, G_f (same convention as the C30 CDP preset); l_ch = 0.05 m reference
        cdp_f_t0: 7.0e6, cdp_f_c0: 100.0e6, cdp_g_f: 180.0, cdp_l_ch: 0.05,
        category: 'Concrete & Masonry Strength Grades', reference: 'Forquin et al., Int. J. Impact Eng. 37 (2010) 416-428'
    },
    'UHPC / Ductal (150 MPa)': {
        density: 2550.0, youngs_modulus: 55.0e9, poissons_ratio: 0.21, yield_stress: 150.0e6, hardening_modulus: 700.0e6, failure_strain: 0.0028, erosion_strain: 0.15, tensile_failure_stress: 12.0e6,
        fc: 150.0e6, ft: 12.0e6, G_f: 300.0, moisture_content: 0.01, dif_cap_compression: 2.5, dif_cap_tension: 5.0,
        rht_A: 1.70, rht_N: 0.58, rht_B: 0.80, rht_M: 0.80, rht_Q0: 0.72, rht_BQ: 0.0105, rht_D1: 0.030, rht_D2: 1.0, rht_p_crush: 50.0e6, rht_p_lock: 8.0e9, rht_alpha0: 1.08, rht_n_comp: 3.0, rht_betac: 0.028, rht_deltat: 0.032, rht_f_el_c: 0.60,
        kc_auto_generate: true, kc_a0: 50.0e6, kc_a1: 0.45, kc_a2: 1.00e-9, kc_a0y: 22.5e6, kc_a1y: 0.45, kc_a2y: 1.00e-9, kc_a1r: 0.75, kc_a2r: 1.33e-9, kc_b1: 1.60, kc_omega: 0.50,
        cscm_alpha: 52.5e6, cscm_theta: 0.48, cscm_lambda: 36.0e6, cscm_beta: 1.5e-8, cscm_R: 4.0, cscm_X0: 420.0e6, cscm_W: 0.03, cscm_D1: 2.5e-9, cscm_D2: 1.0,
        jc_A: 150.0e6, jc_B: 400.0e6, jc_n: 0.30, jc_C: 0.007, jc_m: 1.00, T_melt: 1500.0, T_room: 293.0, Cp: 950.0, mg_gamma0: 1.15, mg_c0: 3800.0, mg_s: 1.38,
        // Drucker-Prager / Mohr-Coulomb strength derived from UCS = fc and phi = 35 deg
        dp_friction_angle: 35.0, dp_cohesion: 3.90e7, dp_dilatancy_angle: 15.0, dp_tensile_cutoff: 12.0e6, provenance: 'hybrid',
        test_method: 'Reactive Powder Concrete (Ductal) Triaxial Compression & Ballistic Penetration Calibration',
        // CDP: derived from this grade's fc, ft, G_f (same convention as the C30 CDP preset); l_ch = 0.05 m reference
        cdp_f_t0: 12.0e6, cdp_f_c0: 150.0e6, cdp_g_f: 300.0, cdp_l_ch: 0.05,
        category: 'Concrete & Masonry Strength Grades', reference: 'Grunwald et al. (2017) UHPC RHT Calibration; Lafarge Holcim Ductal Manual'
    },
    'Fiber-Reinforced Concrete (FRC 60 MPa)': {
        density: 2450.0, youngs_modulus: 39.0e9, poissons_ratio: 0.20, yield_stress: 60.0e6, hardening_modulus: 450.0e6, failure_strain: 0.0045, erosion_strain: 0.15, tensile_failure_stress: 8.5e6,
        fc: 60.0e6, ft: 8.5e6, G_f: 500.0, moisture_content: 0.03, dif_cap_compression: 2.5, dif_cap_tension: 5.0,
        rht_A: 1.62, rht_N: 0.61, rht_B: 0.72, rht_M: 0.80, rht_Q0: 0.68, rht_BQ: 0.0105, rht_D1: 0.04, rht_D2: 1.0, rht_p_crush: 20.0e6, rht_p_lock: 6.0e9, rht_alpha0: 1.18, rht_n_comp: 3.0, rht_betac: 0.032, rht_deltat: 0.036, rht_f_el_c: 0.55,
        kc_auto_generate: true, kc_a0: 20.0e6, kc_a1: 0.45, kc_a2: 2.50e-9, kc_a0y: 9.00e6, kc_a1y: 0.45, kc_a2y: 2.50e-9, kc_a1r: 0.75, kc_a2r: 3.33e-9, kc_b1: 1.40, kc_omega: 0.50,
        cscm_alpha: 21.0e6, cscm_theta: 0.43, cscm_lambda: 14.5e6, cscm_beta: 1.5e-8, cscm_R: 4.0, cscm_X0: 170.0e6, cscm_W: 0.05, cscm_D1: 2.0e-9, cscm_D2: 1.0,
        jc_A: 60.0e6, jc_B: 280.0e6, jc_n: 0.35, jc_C: 0.006, jc_m: 1.00, T_melt: 1500.0, T_room: 293.0, Cp: 920.0, mg_gamma0: 1.05, mg_c0: 3400.0, mg_s: 1.32,
        // Drucker-Prager / Mohr-Coulomb strength derived from UCS = fc and phi = 35 deg
        dp_friction_angle: 35.0, dp_cohesion: 1.56e7, dp_dilatancy_angle: 15.0, dp_tensile_cutoff: 8.5e6, provenance: 'hybrid',
        test_method: 'Steel-Fiber Reinforced Concrete Notched 3-Point Bending Fracture Energy & Triaxial Compression',
        // CDP: derived from this grade's fc, ft, G_f (same convention as the C30 CDP preset); l_ch = 0.05 m reference
        cdp_f_t0: 8.5e6, cdp_f_c0: 60.0e6, cdp_g_f: 500.0, cdp_l_ch: 0.05,
        category: 'Concrete & Masonry Strength Grades', reference: 'Nold, ACI Materials Journal (2012); fib Model Code 2010 FRC'
    },
    'Clay Brick Masonry': {
        density: 1800.0, youngs_modulus: 10.0e9, poissons_ratio: 0.18, yield_stress: 12.0e6, hardening_modulus: 80.0e6, failure_strain: 0.0035, erosion_strain: 0.08, tensile_failure_stress: 1.2e6,
        fc: 12.0e6, ft: 1.2e6, G_f: 40.0, moisture_content: 0.05, dif_cap_compression: 2.0, dif_cap_tension: 4.0,
        rht_A: 1.50, rht_N: 0.65, rht_B: 0.65, rht_M: 0.80, rht_Q0: 0.65, rht_BQ: 0.0105, rht_D1: 0.05, rht_D2: 1.0, rht_p_crush: 4.0e6, rht_p_lock: 4.0e9, rht_alpha0: 1.35, rht_n_comp: 3.0, rht_betac: 0.035, rht_deltat: 0.040, rht_f_el_c: 0.50,
        kc_auto_generate: true, kc_a0: 4.00e6, kc_a1: 0.45, kc_a2: 1.25e-8, kc_a0y: 1.80e6, kc_a1y: 0.45, kc_a2y: 1.25e-8, kc_a1r: 0.75, kc_a2r: 1.67e-8, kc_b1: 1.80, kc_omega: 0.50,
        cscm_alpha: 4.2e6, cscm_theta: 0.35, cscm_lambda: 3.0e6, cscm_beta: 1.5e-8, cscm_R: 4.0, cscm_X0: 35.0e6, cscm_W: 0.06, cscm_D1: 3.0e-9, cscm_D2: 1.0,
        jc_A: 12.0e6, jc_B: 50.0e6, jc_n: 0.45, jc_C: 0.003, jc_m: 1.00, T_melt: 1400.0, T_room: 293.0, Cp: 840.0, mg_gamma0: 0.85, mg_c0: 2200.0, mg_s: 1.15,
        // Drucker-Prager / Mohr-Coulomb strength derived from UCS = fc and phi = 30 deg
        dp_friction_angle: 30.0, dp_cohesion: 3.46e6, dp_dilatancy_angle: 10.0, dp_tensile_cutoff: 1.2e6, provenance: 'hybrid',
        test_method: 'Masonry Prism Compression, Diagonal Tension & Mortar Joint Shear Calibration (Lourenco 1996)',
        // CDP: derived from this grade's fc, ft, G_f (same convention as the C30 CDP preset); l_ch = 0.05 m reference
        cdp_f_t0: 1.2e6, cdp_f_c0: 12.0e6, cdp_g_f: 40.0, cdp_l_ch: 0.05,
        category: 'Concrete & Masonry Strength Grades', reference: 'Lourenco, PhD Thesis TU Delft (1996) Computational Strategies for Masonry'
    },
    'Aerated Autoclaved Concrete (AAC)': {
        density: 600.0, youngs_modulus: 2.0e9, poissons_ratio: 0.15, yield_stress: 4.0e6, hardening_modulus: 20.0e6, failure_strain: 0.0040, erosion_strain: 0.08, tensile_failure_stress: 0.5e6,
        fc: 4.0e6, ft: 0.5e6, G_f: 15.0, moisture_content: 0.06, dif_cap_compression: 2.0, dif_cap_tension: 4.0,
        rht_A: 1.40, rht_N: 0.70, rht_B: 0.60, rht_M: 0.80, rht_Q0: 0.60, rht_BQ: 0.0105, rht_D1: 0.06, rht_D2: 1.0, rht_p_crush: 1.33e6, rht_p_lock: 2.0e9, rht_alpha0: 1.50, rht_n_comp: 3.0, rht_betac: 0.040, rht_deltat: 0.045, rht_f_el_c: 0.50,
        kc_auto_generate: true, kc_a0: 1.33e6, kc_a1: 0.45, kc_a2: 3.75e-8, kc_a0y: 0.60e6, kc_a1y: 0.45, kc_a2y: 3.75e-8, kc_a1r: 0.75, kc_a2r: 5.00e-8, kc_b1: 2.00, kc_omega: 0.50,
        cscm_alpha: 1.4e6, cscm_theta: 0.30, cscm_lambda: 1.0e6, cscm_beta: 1.5e-8, cscm_R: 4.0, cscm_X0: 12.0e6, cscm_W: 0.08, cscm_D1: 4.0e-9, cscm_D2: 1.0,
        jc_A: 4.0e6, jc_B: 15.0e6, jc_n: 0.50, jc_C: 0.002, jc_m: 1.00, T_melt: 1400.0, T_room: 293.0, Cp: 1000.0, mg_gamma0: 0.50, mg_c0: 1200.0, mg_s: 1.10,
        // Drucker-Prager / Mohr-Coulomb strength derived from UCS = fc and phi = 30 deg
        dp_friction_angle: 30.0, dp_cohesion: 1.15e6, dp_dilatancy_angle: 10.0, dp_tensile_cutoff: 0.5e6, provenance: 'hybrid',
        test_method: 'EN 772-1 Cellular Concrete Uniaxial Compression & Porous P-Alpha Compaction Calibration',
        // CDP: derived from this grade's fc, ft, G_f (same convention as the C30 CDP preset); l_ch = 0.05 m reference
        cdp_f_t0: 0.5e6, cdp_f_c0: 4.0e6, cdp_g_f: 15.0, cdp_l_ch: 0.05,
        category: 'Concrete & Masonry Strength Grades', reference: 'RILEM Autoclaved Aerated Concrete (AAC) Design & Testing Manual'
    },

    // ---------------------------------------------------------
    // 4. Soils, Rocks & Geomaterial Strengths
    // ---------------------------------------------------------
    'Soft Marine Clay (Cu = 25 kPa)': {
        density: 1600.0, youngs_modulus: 15.0e6, poissons_ratio: 0.45, yield_stress: 0.025e6, hardening_modulus: 0.1e6, failure_strain: 0.20, tensile_failure_stress: 0.005e6,
        jc_A: 0.025e6, jc_B: 0.10e6, jc_n: 0.50, jc_C: 0.050, jc_m: 1.00, T_melt: 1400.0, T_room: 293.0, Cp: 1200.0, mg_gamma0: 0.50, mg_c0: 1500.0, mg_s: 1.40,
        // Undrained clay (phi_u = 0, c = Cu) + DiMaggio-Sandler consolidation cap; strength & cap parameters are typical literature ranges
        dp_friction_angle: 0.0, dp_cohesion: 2.50e4, dp_dilatancy_angle: 0.0, dp_tensile_cutoff: 0.005e6, k0_earth_pressure: 0.65,
        cap_X0: 6.0e4, cap_W: 0.35, cap_D1: 2.0e-6, cap_D2: 1.0e-12, cap_R: 2.5, provenance: 'hybrid',
        test_method: 'Undrained Unconsolidated (UU) Triaxial Compression, Vane Shear & Oedometer Consolidation',
        category: 'Soils, Rocks & Geomaterial Strengths', reference: 'Wood, Soil Behaviour & Critical State Soil Mechanics (1990)'
    },
    'Stiff Silty Clay (Cu = 100 kPa)': {
        density: 1850.0, youngs_modulus: 50.0e6, poissons_ratio: 0.40, yield_stress: 0.10e6, hardening_modulus: 0.5e6, failure_strain: 0.15, tensile_failure_stress: 0.02e6,
        jc_A: 0.10e6, jc_B: 0.30e6, jc_n: 0.45, jc_C: 0.030, jc_m: 1.00, T_melt: 1400.0, T_room: 293.0, Cp: 1100.0, mg_gamma0: 0.65, mg_c0: 1600.0, mg_s: 1.45,
        dp_friction_angle: 0.0, dp_cohesion: 1.00e5, dp_dilatancy_angle: 0.0, dp_tensile_cutoff: 0.02e6, k0_earth_pressure: 0.80,
        cap_X0: 2.5e5, cap_W: 0.25, cap_D1: 8.0e-7, cap_D2: 5.0e-13, cap_R: 2.2, provenance: 'hybrid',
        test_method: 'Overconsolidated Undrained Triaxial Compression & High-Pressure Consolidation Cap Fit',
        category: 'Soils, Rocks & Geomaterial Strengths', reference: 'Terzaghi, Peck & Mesri, Soil Mechanics in Engineering Practice (1996)'
    },
    'Saturated Mud / Slurry (Geotechnical Soil)': {
        density: 1500.0, youngs_modulus: 2.5e6, poissons_ratio: 0.48, yield_stress: 0.010e6, hardening_modulus: 0.05e6, failure_strain: 0.80, tensile_failure_stress: 0.001e6,
        jc_A: 0.010e6, jc_B: 0.05e6, jc_n: 0.50, jc_C: 0.080, jc_m: 1.00, T_melt: 1400.0, T_room: 293.0, Cp: 2400.0, mg_gamma0: 0.35, mg_c0: 1520.0, mg_s: 1.60,
        dp_friction_angle: 0.0, dp_cohesion: 1.00e4, dp_dilatancy_angle: 0.0, dp_tensile_cutoff: 0.001e6, k0_earth_pressure: 0.90,
        cap_X0: 2.0e4, cap_W: 0.45, cap_D1: 5.0e-6, cap_D2: 1.0e-12, cap_R: 3.0, provenance: 'hybrid',
        test_method: 'Saturated Seabed Sediment Vane Shear & Acoustic Wave Speed Characterization',
        category: 'Soils, Rocks & Geomaterial Strengths', reference: 'Mitchell & Soga, Fundamentals of Soil Behavior (2005)'
    },
    'Loose Dry Sand (Dr = 30%)': {
        density: 1550.0, youngs_modulus: 30.0e6, poissons_ratio: 0.30, yield_stress: 0.05e6, hardening_modulus: 0.2e6, failure_strain: 0.15, tensile_failure_stress: 0.001e6,
        jc_A: 0.05e6, jc_B: 0.20e6, jc_n: 0.50, jc_C: 0.010, jc_m: 1.00, T_melt: 1700.0, T_room: 293.0, Cp: 800.0, mg_gamma0: 0.45, mg_c0: 450.0, mg_s: 1.35,
        dp_friction_angle: 30.0, dp_cohesion: 1.00e3, dp_dilatancy_angle: 0.0, dp_tensile_cutoff: 0.001e6, k0_earth_pressure: 0.50,
        cap_X0: 1.0e5, cap_W: 0.30, cap_D1: 1.5e-6, cap_D2: 5.0e-13, cap_R: 2.5, provenance: 'hybrid',
        test_method: 'Drained Triaxial Compression & DiMaggio-Sandler Hydrostatic Compaction Cap Fit',
        category: 'Soils, Rocks & Geomaterial Strengths', reference: 'Lade & Duncan (1975); DiMaggio & Sandler, J. Eng. Mech. Div. ASCE 97 (1971)'
    },
    'Dense Compacted Sand (Dr = 85%)': {
        density: 1800.0, youngs_modulus: 100.0e6, poissons_ratio: 0.30, yield_stress: 0.25e6, hardening_modulus: 1.0e6, failure_strain: 0.10, tensile_failure_stress: 0.005e6,
        jc_A: 0.25e6, jc_B: 0.80e6, jc_n: 0.40, jc_C: 0.015, jc_m: 1.00, T_melt: 1700.0, T_room: 293.0, Cp: 800.0, mg_gamma0: 0.60, mg_c0: 1650.0, mg_s: 1.40,
        dp_friction_angle: 41.0, dp_cohesion: 2.00e3, dp_dilatancy_angle: 10.0, dp_tensile_cutoff: 0.005e6, k0_earth_pressure: 0.35,
        cap_X0: 5.0e5, cap_W: 0.18, cap_D1: 4.0e-7, cap_D2: 1.0e-13, cap_R: 2.2, provenance: 'hybrid',
        test_method: 'Drained Triaxial Shear, Dilatancy & High-Confinement Sandler-Rubin Cap Calibration',
        category: 'Soils, Rocks & Geomaterial Strengths', reference: 'Lade & Nelson (1987); Sandler & Rubin, J. Eng. Mech. Div. ASCE 105 (1979)'
    },
    'Compacted Gravel Subgrade': {
        density: 2100.0, youngs_modulus: 200.0e6, poissons_ratio: 0.28, yield_stress: 0.50e6, hardening_modulus: 2.0e6, failure_strain: 0.08, tensile_failure_stress: 0.01e6,
        jc_A: 0.50e6, jc_B: 1.50e6, jc_n: 0.35, jc_C: 0.015, jc_m: 1.00, T_melt: 1700.0, T_room: 293.0, Cp: 850.0, mg_gamma0: 0.75, mg_c0: 1850.0, mg_s: 1.42,
        dp_friction_angle: 40.0, dp_cohesion: 3.00e3, dp_dilatancy_angle: 8.0, dp_tensile_cutoff: 0.01e6, k0_earth_pressure: 0.36,
        cap_X0: 1.0e6, cap_W: 0.15, cap_D1: 2.5e-7, cap_D2: 5.0e-14, cap_R: 2.0, provenance: 'hybrid',
        test_method: 'Large-Scale Triaxial Compression & Resilient Modulus Subgrade Characterization',
        category: 'Soils, Rocks & Geomaterial Strengths', reference: 'AASHTO Pavement Design Subgrade Manual; Holtz & Kovacs (1981)'
    },
    'Westerly Granite': {
        density: 2640.0, youngs_modulus: 60.0e9, poissons_ratio: 0.25, yield_stress: 200.0e6, hardening_modulus: 5.0e9, failure_strain: 0.015, tensile_failure_stress: 15.0e6,
        jc_A: 200.0e6, jc_B: 800.0e6, jc_n: 0.30, jc_C: 0.005, jc_m: 1.00, T_melt: 1500.0, T_room: 293.0, Cp: 790.0, mg_gamma0: 1.50, mg_c0: 3950.0, mg_s: 1.40,
        dp_friction_angle: 50.0, dp_cohesion: 3.64e7, dp_dilatancy_angle: 10.0, dp_tensile_cutoff: 15.0e6, k0_earth_pressure: 0.50,
        hb_sigma_ci: 200.0e6, hb_mi: 32.0, hb_gsi: 90.0, hb_D: 0.0, provenance: 'hybrid',
        test_method: 'Triaxial Rock Compression (Hoek-Brown mi=32) & LASL Shock Hugoniot (Marsh 1980)',
        category: 'Soils, Rocks & Geomaterial Strengths', reference: 'Marsh, LASL Shock Hugoniot Data (1980); Hoek (2007) Practical Rock Engineering'
    },
    'Basalt (Hard Igneous Rock)': {
        density: 2900.0, youngs_modulus: 75.0e9, poissons_ratio: 0.24, yield_stress: 250.0e6, hardening_modulus: 6.0e9, failure_strain: 0.012, tensile_failure_stress: 18.0e6,
        jc_A: 250.0e6, jc_B: 900.0e6, jc_n: 0.28, jc_C: 0.005, jc_m: 1.00, T_melt: 1500.0, T_room: 293.0, Cp: 840.0, mg_gamma0: 1.45, mg_c0: 4800.0, mg_s: 1.35,
        dp_friction_angle: 50.0, dp_cohesion: 4.55e7, dp_dilatancy_angle: 10.0, dp_tensile_cutoff: 18.0e6, k0_earth_pressure: 0.50,
        hb_sigma_ci: 250.0e6, hb_mi: 25.0, hb_gsi: 88.0, hb_D: 0.0, provenance: 'hybrid',
        test_method: 'Triaxial Rock Compression (Hoek-Brown mi=25) & Planar Shock Wave Hugoniot',
        category: 'Soils, Rocks & Geomaterial Strengths', reference: 'Jaeger, Cook, & Zimmerman, Fundamentals of Rock Mechanics (2007)'
    },
    'Berea Sandstone': {
        density: 2150.0, youngs_modulus: 18.0e9, poissons_ratio: 0.20, yield_stress: 50.0e6, hardening_modulus: 1.5e9, failure_strain: 0.020, tensile_failure_stress: 4.0e6,
        jc_A: 50.0e6, jc_B: 250.0e6, jc_n: 0.35, jc_C: 0.005, jc_m: 1.00, T_melt: 1600.0, T_room: 293.0, Cp: 850.0, mg_gamma0: 1.10, mg_c0: 2800.0, mg_s: 1.30,
        dp_friction_angle: 32.0, dp_cohesion: 1.39e7, dp_dilatancy_angle: 8.0, dp_tensile_cutoff: 4.0e6, k0_earth_pressure: 0.47,
        cap_X0: 1.2e8, cap_W: 0.14, cap_D1: 2.5e-9, cap_D2: 0.0, cap_R: 3.0,
        hb_sigma_ci: 50.0e6, hb_mi: 17.0, hb_gsi: 80.0, hb_D: 0.0, provenance: 'hybrid',
        test_method: 'Porous Sandstone Hydrostatic Pore-Collapse Cap & Hoek-Brown Triaxial Compression',
        category: 'Soils, Rocks & Geomaterial Strengths', reference: 'Zhang, Wong & Davis, Int. J. Rock Mech. Min. Sci. 27 (1990) / (2000)'
    },
    'Limestone (Solnhofen)': {
        density: 2600.0, youngs_modulus: 50.0e9, poissons_ratio: 0.28, yield_stress: 120.0e6, hardening_modulus: 3.5e9, failure_strain: 0.015, tensile_failure_stress: 8.0e6,
        jc_A: 120.0e6, jc_B: 500.0e6, jc_n: 0.32, jc_C: 0.005, jc_m: 1.00, T_melt: 1500.0, T_room: 293.0, Cp: 820.0, mg_gamma0: 1.40, mg_c0: 3700.0, mg_s: 1.38,
        dp_friction_angle: 35.0, dp_cohesion: 3.12e7, dp_dilatancy_angle: 8.0, dp_tensile_cutoff: 8.0e6, k0_earth_pressure: 0.43,
        cap_X0: 2.0e8, cap_W: 0.10, cap_D1: 1.5e-9, cap_D2: 0.0, cap_R: 3.0,
        hb_sigma_ci: 120.0e6, hb_mi: 10.0, hb_gsi: 85.0, hb_D: 0.0, provenance: 'hybrid',
        test_method: 'Solnhofen Limestone Shock Wave Hugoniot (Ahrens & Gregson 1964) & Triaxial Cap Fit',
        category: 'Soils, Rocks & Geomaterial Strengths', reference: 'Ahrens & Gregson, J. Geophys. Res. 69 (1964) 4839-4874'
    },
    'Shale (Sedimentary Rock)': {
        density: 2400.0, youngs_modulus: 25.0e9, poissons_ratio: 0.22, yield_stress: 80.0e6, hardening_modulus: 2.0e9, failure_strain: 0.018, tensile_failure_stress: 6.0e6,
        jc_A: 80.0e6, jc_B: 350.0e6, jc_n: 0.32, jc_C: 0.005, jc_m: 1.00, T_melt: 1500.0, T_room: 293.0, Cp: 880.0, mg_gamma0: 1.20, mg_c0: 3200.0, mg_s: 1.35,
        dp_friction_angle: 25.0, dp_cohesion: 2.55e7, dp_dilatancy_angle: 5.0, dp_tensile_cutoff: 6.0e6, k0_earth_pressure: 0.58,
        cap_X0: 1.5e8, cap_W: 0.12, cap_D1: 2.0e-9, cap_D2: 0.0, cap_R: 2.8,
        hb_sigma_ci: 80.0e6, hb_mi: 6.0, hb_gsi: 75.0, hb_D: 0.0, provenance: 'hybrid',
        test_method: 'Undrained/Drained Triaxial Core Compression & Ultrasonic Acoustic Logging (Horsrud 2001)',
        category: 'Soils, Rocks & Geomaterial Strengths', reference: 'Horsrud, J. Pet. Sci. Eng. 31 (2001) 137-155'
    },
    'Ice / Permafrost (-5°C)': {
        density: 917.0, youngs_modulus: 9.0e9, poissons_ratio: 0.33, yield_stress: 5.0e6, hardening_modulus: 100.0e6, failure_strain: 0.050, tensile_failure_stress: 1.5e6,
        jc_A: 5.0e6, jc_B: 20.0e6, jc_n: 0.50, jc_C: 0.020, jc_m: 1.00, T_melt: 273.15, T_room: 268.15, Cp: 2050.0, mg_gamma0: 1.00, mg_c0: 2950.0, mg_s: 1.30,
        dp_friction_angle: 15.0, dp_cohesion: 1.92e6, dp_dilatancy_angle: 0.0, dp_tensile_cutoff: 1.5e6, k0_earth_pressure: 0.75,
        hb_sigma_ci: 5.0e6, hb_mi: 7.0, hb_gsi: 95.0, hb_D: 0.0, provenance: 'hybrid',
        test_method: 'Polycrystalline Ice Ih (-5°C) Triaxial Compression & Shock Wave Hugoniot',
        category: 'Soils, Rocks & Geomaterial Strengths', reference: 'Schulson, JOM 51 (1999) 21-27; Larson (1984) Shock Wave Studies of Ice'
    },

    // ---------------------------------------------------------
    // 5. Energetic Solids & Unreacted Explosives (All 32 Compositions)
    // ---------------------------------------------------------
    'Aluminized ANFO (Unreacted)': {
        density: 1150.0, youngs_modulus: 2.5e9, poissons_ratio: 0.35, yield_stress: 8.0e6, hardening_modulus: 50.0e6, failure_strain: 0.10, tensile_failure_stress: 2.0e6,
        jc_A: 8.0e6, jc_B: 30.0e6, jc_n: 0.40, jc_C: 0.010, jc_m: 1.00, T_melt: 442.0, T_room: 293.0, Cp: 1380.0, mg_gamma0: 0.75, mg_c0: 2100.0, mg_s: 1.50,
        provenance: 'hybrid', test_method: 'Unreacted Granular Explosive Compaction & Porous Hugoniot',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'Dobratz & Crawford, LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    'Ammonal (Unreacted)': {
        density: 1550.0, youngs_modulus: 4.0e9, poissons_ratio: 0.35, yield_stress: 12.0e6, hardening_modulus: 80.0e6, failure_strain: 0.08, tensile_failure_stress: 3.0e6,
        jc_A: 12.0e6, jc_B: 40.0e6, jc_n: 0.40, jc_C: 0.010, jc_m: 1.00, T_melt: 442.0, T_room: 293.0, Cp: 1250.0, mg_gamma0: 0.85, mg_c0: 2300.0, mg_s: 1.55,
        provenance: 'hybrid', test_method: 'Unreacted Cast/Pressed Explosive Shock Hugoniot',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'Gibbs & Popolato, LASL Explosive Property Data (1980)'
    },
    'ANFO (Unreacted)': {
        density: 930.0, youngs_modulus: 1.8e9, poissons_ratio: 0.35, yield_stress: 5.0e6, hardening_modulus: 30.0e6, failure_strain: 0.12, tensile_failure_stress: 1.2e6,
        jc_A: 5.0e6, jc_B: 20.0e6, jc_n: 0.45, jc_C: 0.010, jc_m: 1.00, T_melt: 442.0, T_room: 293.0, Cp: 1420.0, mg_gamma0: 0.65, mg_c0: 1950.0, mg_s: 1.45,
        provenance: 'hybrid', test_method: 'Prilled Ammonium Nitrate / Fuel Oil Unreacted Shock Hugoniot',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'Dobratz & Crawford, LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    'Baratol (Unreacted)': {
        density: 2550.0, youngs_modulus: 12.0e9, poissons_ratio: 0.30, yield_stress: 25.0e6, hardening_modulus: 150.0e6, failure_strain: 0.05, tensile_failure_stress: 5.0e6,
        jc_A: 25.0e6, jc_B: 80.0e6, jc_n: 0.35, jc_C: 0.010, jc_m: 1.00, T_melt: 354.0, T_room: 293.0, Cp: 820.0, mg_gamma0: 1.20, mg_c0: 2400.0, mg_s: 1.66,
        provenance: 'experimental', test_method: 'Wedge & Plate Impact Unreacted Shock Hugoniot (Marsh LASL 1980)',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'Marsh, LASL Shock Hugoniot Data (1980); Gibbs & Popolato (1980)'
    },
    'C-4 (Unreacted)': {
        density: 1601.0, youngs_modulus: 4.5e9, poissons_ratio: 0.38, yield_stress: 15.0e6, hardening_modulus: 100.0e6, failure_strain: 0.15, tensile_failure_stress: 4.0e6,
        jc_A: 15.0e6, jc_B: 50.0e6, jc_n: 0.40, jc_C: 0.015, jc_m: 1.00, T_melt: 477.0, T_room: 293.0, Cp: 1200.0, mg_gamma0: 1.10, mg_c0: 2400.0, mg_s: 1.58,
        provenance: 'experimental', test_method: 'Unreacted Plastic-Bonded Explosive Plate Impact Hugoniot',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'Dobratz & Crawford, LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    'Composition A-3 (Unreacted)': {
        density: 1650.0, youngs_modulus: 7.0e9, poissons_ratio: 0.34, yield_stress: 22.0e6, hardening_modulus: 140.0e6, failure_strain: 0.06, tensile_failure_stress: 6.0e6,
        jc_A: 22.0e6, jc_B: 70.0e6, jc_n: 0.35, jc_C: 0.010, jc_m: 1.00, T_melt: 477.0, T_room: 293.0, Cp: 1180.0, mg_gamma0: 0.95, mg_c0: 2500.0, mg_s: 1.60,
        provenance: 'experimental', test_method: 'Pressed RDX/Wax Unreacted Shock Hugoniot & Mechanical Compression',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'Gibbs & Popolato, LASL Explosive Property Data (1980)'
    },
    'Composition B (Unreacted)': {
        density: 1717.0, youngs_modulus: 7.2e9, poissons_ratio: 0.34, yield_stress: 35.0e6, hardening_modulus: 70.0e6, failure_strain: 0.15, tensile_failure_stress: 40.0e6,
        jc_A: 35.0e6, jc_B: 70.0e6, jc_n: 0.30, jc_C: 0.010, jc_m: 1.00, T_melt: 354.0, T_room: 293.0, Cp: 1050.0, mg_gamma0: 0.72, mg_c0: 2450.0, mg_s: 1.95,
        provenance: 'experimental', test_method: 'Cast 60/40 RDX/TNT Unreacted Shock Hugoniot (Marsh LASL 1980)',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'Marsh, LASL Shock Hugoniot Data (1980); Dobratz UCRL-52997 (1985)'
    },
    'Composition C-3 (Unreacted)': {
        density: 1600.0, youngs_modulus: 3.5e9, poissons_ratio: 0.38, yield_stress: 10.0e6, hardening_modulus: 70.0e6, failure_strain: 0.18, tensile_failure_stress: 3.0e6,
        jc_A: 10.0e6, jc_B: 40.0e6, jc_n: 0.40, jc_C: 0.015, jc_m: 1.00, T_melt: 354.0, T_room: 293.0, Cp: 1220.0, mg_gamma0: 0.88, mg_c0: 2400.0, mg_s: 1.55,
        provenance: 'experimental', test_method: 'Plasticized RDX Unreacted Mechanical & Shock Characterization',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'Gibbs & Popolato, LASL Explosive Property Data (1980)'
    },
    'Cyclotol (Unreacted)': {
        density: 1754.0, youngs_modulus: 10.0e9, poissons_ratio: 0.32, yield_stress: 32.0e6, hardening_modulus: 200.0e6, failure_strain: 0.04, tensile_failure_stress: 8.0e6,
        jc_A: 32.0e6, jc_B: 100.0e6, jc_n: 0.33, jc_C: 0.010, jc_m: 1.00, T_melt: 354.0, T_room: 293.0, Cp: 1120.0, mg_gamma0: 1.05, mg_c0: 2750.0, mg_s: 1.64,
        provenance: 'experimental', test_method: '75/25 RDX/TNT Unreacted Wedge & Plate Impact Shock Hugoniot',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'Dobratz & Crawford, LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    'Heavy ANFO (Unreacted)': {
        density: 1250.0, youngs_modulus: 3.0e9, poissons_ratio: 0.36, yield_stress: 9.0e6, hardening_modulus: 60.0e6, failure_strain: 0.11, tensile_failure_stress: 2.2e6,
        jc_A: 9.0e6, jc_B: 35.0e6, jc_n: 0.40, jc_C: 0.010, jc_m: 1.00, T_melt: 442.0, T_room: 293.0, Cp: 1350.0, mg_gamma0: 0.78, mg_c0: 2150.0, mg_s: 1.52,
        provenance: 'hybrid', test_method: 'Emulsion/ANFO Blend Unreacted Shock Hugoniot',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'Persson, Holmberg & Lee, Rock Blasting and Explosives Engineering (1994)'
    },
    'HMX (Unreacted)': {
        density: 1891.0, youngs_modulus: 18.0e9, poissons_ratio: 0.28, yield_stress: 55.0e6, hardening_modulus: 350.0e6, failure_strain: 0.03, tensile_failure_stress: 12.0e6,
        jc_A: 55.0e6, jc_B: 160.0e6, jc_n: 0.28, jc_C: 0.010, jc_m: 1.00, T_melt: 550.0, T_room: 293.0, Cp: 1050.0, mg_gamma0: 1.15, mg_c0: 2900.0, mg_s: 1.70,
        provenance: 'experimental', test_method: 'Pressed Beta-HMX Unreacted Gas-Gun Shock Hugoniot (Marsh 1980)',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'Marsh, LASL Shock Hugoniot Data (1980); Dobratz & Crawford UCRL-52997 (1985)'
    },
    'LX-04 (Unreacted)': {
        density: 1865.0, youngs_modulus: 8.5e9, poissons_ratio: 0.36, yield_stress: 38.0e6, hardening_modulus: 95.0e6, failure_strain: 0.08, tensile_failure_stress: 10.0e6,
        jc_A: 38.0e6, jc_B: 100.0e6, jc_n: 0.30, jc_C: 0.010, jc_m: 1.00, T_melt: 550.0, T_room: 293.0, Cp: 1120.0, mg_gamma0: 0.85, mg_c0: 2450.0, mg_s: 1.85,
        provenance: 'experimental', test_method: '85/15 HMX/Viton-A Unreacted Wedge & Manganin Gauge Shock Hugoniot',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'Dobratz & Crawford, LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    'LX-07 (Unreacted)': {
        density: 1865.0, youngs_modulus: 9.0e9, poissons_ratio: 0.35, yield_stress: 40.0e6, hardening_modulus: 105.0e6, failure_strain: 0.07, tensile_failure_stress: 10.5e6,
        jc_A: 40.0e6, jc_B: 105.0e6, jc_n: 0.30, jc_C: 0.010, jc_m: 1.00, T_melt: 550.0, T_room: 293.0, Cp: 1090.0, mg_gamma0: 0.88, mg_c0: 2480.0, mg_s: 1.84,
        provenance: 'experimental', test_method: '90/10 HMX/Viton-A Unreacted Plate Impact Shock Hugoniot',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'Dobratz & Crawford, LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    'LX-10 (Unreacted)': {
        density: 1865.0, youngs_modulus: 9.2e9, poissons_ratio: 0.35, yield_stress: 42.0e6, hardening_modulus: 110.0e6, failure_strain: 0.07, tensile_failure_stress: 11.0e6,
        jc_A: 42.0e6, jc_B: 110.0e6, jc_n: 0.30, jc_C: 0.010, jc_m: 1.00, T_melt: 550.0, T_room: 293.0, Cp: 1090.0, mg_gamma0: 0.90, mg_c0: 2500.0, mg_s: 1.82,
        provenance: 'experimental', test_method: '95/5 HMX/Viton-A Unreacted Plate Impact Shock Hugoniot',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'Dobratz & Crawford, LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    'LX-14 (Unreacted)': {
        density: 1835.0, youngs_modulus: 9.0e9, poissons_ratio: 0.35, yield_stress: 44.0e6, hardening_modulus: 95.0e6, failure_strain: 0.09, tensile_failure_stress: 12.0e6,
        jc_A: 44.0e6, jc_B: 105.0e6, jc_n: 0.30, jc_C: 0.010, jc_m: 1.00, T_melt: 550.0, T_room: 293.0, Cp: 1080.0, mg_gamma0: 0.88, mg_c0: 2550.0, mg_s: 1.86,
        provenance: 'experimental', test_method: '95.5/4.5 HMX/Estane Unreacted Gas-Gun Shock Hugoniot',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'Dobratz & Crawford, LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    'LX-17 (Unreacted)': {
        density: 1900.0, youngs_modulus: 10.5e9, poissons_ratio: 0.35, yield_stress: 52.0e6, hardening_modulus: 105.0e6, failure_strain: 0.10, tensile_failure_stress: 62.0e6,
        jc_A: 52.0e6, jc_B: 105.0e6, jc_n: 0.30, jc_C: 0.010, jc_m: 1.00, T_melt: 623.0, T_room: 293.0, Cp: 990.0, mg_gamma0: 0.64, mg_c0: 2020.0, mg_s: 2.15,
        provenance: 'experimental', test_method: '92.5/7.5 TATB/Kel-F 800 Unreacted Gas-Gun Shock Hugoniot',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'Tarver & Chidester (2005); Dobratz & Crawford UCRL-52997 (1985)'
    },
    'Mining Emulsion (Unreacted)': {
        density: 1200.0, youngs_modulus: 1.5e9, poissons_ratio: 0.40, yield_stress: 3.0e6, hardening_modulus: 15.0e6, failure_strain: 0.25, tensile_failure_stress: 0.5e6,
        jc_A: 3.0e6, jc_B: 10.0e6, jc_n: 0.50, jc_C: 0.020, jc_m: 1.00, T_melt: 360.0, T_room: 293.0, Cp: 1500.0, mg_gamma0: 0.60, mg_c0: 1800.0, mg_s: 1.40,
        provenance: 'hybrid', test_method: 'Microballoon-Sensitized Ammonium Nitrate Emulsion Unreacted Hugoniot',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'Persson, Holmberg & Lee, Rock Blasting and Explosives Engineering (1994)'
    },
    'Nitromethane (Unreacted)': {
        density: 1128.0, youngs_modulus: 2.0e9, poissons_ratio: 0.45, yield_stress: 1.0e6, hardening_modulus: 5.0e6, failure_strain: 0.50, tensile_failure_stress: 0.5e6,
        jc_A: 1.0e6, jc_B: 5.0e6, jc_n: 0.10, jc_C: 0.010, jc_m: 1.00, T_melt: 244.0, T_room: 293.0, Cp: 1730.0, mg_gamma0: 0.90, mg_c0: 1650.0, mg_s: 1.63,
        provenance: 'experimental', test_method: 'Liquid Nitromethane Shock Hugoniot (Marsh LASL 1980)',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'Marsh, LASL Shock Hugoniot Data (1980); Dobratz UCRL-52997 (1985)'
    },
    'Octol (Unreacted)': {
        density: 1810.0, youngs_modulus: 11.0e9, poissons_ratio: 0.31, yield_stress: 30.0e6, hardening_modulus: 190.0e6, failure_strain: 0.04, tensile_failure_stress: 8.0e6,
        jc_A: 30.0e6, jc_B: 100.0e6, jc_n: 0.33, jc_C: 0.010, jc_m: 1.00, T_melt: 354.0, T_room: 293.0, Cp: 1130.0, mg_gamma0: 1.06, mg_c0: 2800.0, mg_s: 1.65,
        provenance: 'experimental', test_method: '75/25 HMX/TNT Cast Unreacted Wedge & Plate Impact Shock Hugoniot',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'Gibbs & Popolato, LASL Explosive Property Data (1980)'
    },
    'PBX 9404 (Unreacted)': {
        density: 1840.0, youngs_modulus: 9.5e9, poissons_ratio: 0.34, yield_stress: 45.0e6, hardening_modulus: 150.0e6, failure_strain: 0.05, tensile_failure_stress: 12.0e6,
        jc_A: 45.0e6, jc_B: 120.0e6, jc_n: 0.30, jc_C: 0.010, jc_m: 1.00, T_melt: 550.0, T_room: 293.0, Cp: 1100.0, mg_gamma0: 0.88, mg_c0: 2430.0, mg_s: 1.88,
        provenance: 'experimental', test_method: '94/3/3 HMX/NC/CEF Unreacted Wedge & Gas-Gun Shock Hugoniot (Marsh 1980)',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'Marsh, LASL Shock Hugoniot Data (1980); Dobratz UCRL-52997 (1985)'
    },
    'PBX 9501 (Unreacted)': {
        density: 1840.0, youngs_modulus: 9.0e9, poissons_ratio: 0.35, yield_stress: 45.0e6, hardening_modulus: 90.0e6, failure_strain: 0.10, tensile_failure_stress: 55.0e6,
        jc_A: 45.0e6, jc_B: 90.0e6, jc_n: 0.30, jc_C: 0.010, jc_m: 1.00, T_melt: 550.0, T_room: 293.0, Cp: 1080.0, mg_gamma0: 0.68, mg_c0: 2600.0, mg_s: 1.90,
        provenance: 'experimental', test_method: '95/2.5/2.5 HMX/Estane/BDNPA-F Unreacted Gas-Gun Shock Hugoniot',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'Gibbs & Popolato, LASL Explosive Property Data (1980)'
    },
    'PBX 9502 (Unreacted)': {
        density: 1895.0, youngs_modulus: 10.0e9, poissons_ratio: 0.35, yield_stress: 50.0e6, hardening_modulus: 100.0e6, failure_strain: 0.10, tensile_failure_stress: 60.0e6,
        jc_A: 50.0e6, jc_B: 100.0e6, jc_n: 0.30, jc_C: 0.010, jc_m: 1.00, T_melt: 623.0, T_room: 293.0, Cp: 1000.0, mg_gamma0: 0.65, mg_c0: 2050.0, mg_s: 2.12,
        provenance: 'experimental', test_method: '95/5 TATB/Kel-F 800 Unreacted Gas-Gun Shock Hugoniot (Dick et al. 1988)',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'Dick, Forest, Ramsay & Seitz, J. Appl. Phys. 63 (1988) 4881; Tarver et al.'
    },
    'PE-10 (Unreacted)': {
        density: 1580.0, youngs_modulus: 4.0e9, poissons_ratio: 0.37, yield_stress: 12.0e6, hardening_modulus: 80.0e6, failure_strain: 0.12, tensile_failure_stress: 3.5e6,
        jc_A: 12.0e6, jc_B: 45.0e6, jc_n: 0.40, jc_C: 0.012, jc_m: 1.00, T_melt: 477.0, T_room: 293.0, Cp: 1230.0, mg_gamma0: 0.86, mg_c0: 2380.0, mg_s: 1.54,
        provenance: 'hybrid', test_method: '86/14 PETN/Plasticizer Unreacted Shock Hugoniot',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'UK MOD Plastic Explosive Specification (PE-10)'
    },
    'PE-12 (Unreacted)': {
        density: 1600.0, youngs_modulus: 4.2e9, poissons_ratio: 0.37, yield_stress: 13.0e6, hardening_modulus: 85.0e6, failure_strain: 0.12, tensile_failure_stress: 3.8e6,
        jc_A: 13.0e6, jc_B: 48.0e6, jc_n: 0.40, jc_C: 0.012, jc_m: 1.00, T_melt: 477.0, T_room: 293.0, Cp: 1220.0, mg_gamma0: 0.88, mg_c0: 2400.0, mg_s: 1.55,
        provenance: 'hybrid', test_method: 'Plasticized RDX/PETN Unreacted Shock Hugoniot',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'UK MOD Plastic Explosive Specification (PE-12)'
    },
    'PE-4 (Unreacted)': {
        density: 1600.0, youngs_modulus: 4.0e9, poissons_ratio: 0.38, yield_stress: 14.0e6, hardening_modulus: 90.0e6, failure_strain: 0.14, tensile_failure_stress: 3.6e6,
        jc_A: 14.0e6, jc_B: 46.0e6, jc_n: 0.40, jc_C: 0.014, jc_m: 1.00, T_melt: 477.0, T_room: 293.0, Cp: 1210.0, mg_gamma0: 0.88, mg_c0: 2410.0, mg_s: 1.56,
        provenance: 'experimental', test_method: '88/12 RDX/Lithium-Stearate Grease Unreacted Shock Hugoniot',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'UK MOD DEF STAN 13-135 (PE-4) / AWE Shock Data'
    },
    'PE-8 (Unreacted)': {
        density: 1620.0, youngs_modulus: 4.4e9, poissons_ratio: 0.37, yield_stress: 14.5e6, hardening_modulus: 95.0e6, failure_strain: 0.13, tensile_failure_stress: 3.9e6,
        jc_A: 14.5e6, jc_B: 49.0e6, jc_n: 0.40, jc_C: 0.013, jc_m: 1.00, T_melt: 477.0, T_room: 293.0, Cp: 1200.0, mg_gamma0: 0.89, mg_c0: 2430.0, mg_s: 1.57,
        provenance: 'hybrid', test_method: '88/12 RDX/DOA-Binder Unreacted Shock Hugoniot',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'UK MOD PE-8 Ordnance Specification (Chemring Energetics)'
    },
    'Pentolite (Unreacted)': {
        density: 1700.0, youngs_modulus: 8.5e9, poissons_ratio: 0.33, yield_stress: 26.0e6, hardening_modulus: 170.0e6, failure_strain: 0.06, tensile_failure_stress: 6.5e6,
        jc_A: 26.0e6, jc_B: 85.0e6, jc_n: 0.36, jc_C: 0.010, jc_m: 1.00, T_melt: 354.0, T_room: 293.0, Cp: 1160.0, mg_gamma0: 0.98, mg_c0: 2680.0, mg_s: 1.61,
        provenance: 'experimental', test_method: '50/50 PETN/TNT Cast Unreacted Wedge & Plate Impact Shock Hugoniot',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'Dobratz & Crawford, LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    'PETN (Unreacted)': {
        density: 1770.0, youngs_modulus: 14.0e9, poissons_ratio: 0.29, yield_stress: 40.0e6, hardening_modulus: 250.0e6, failure_strain: 0.03, tensile_failure_stress: 10.0e6,
        jc_A: 40.0e6, jc_B: 125.0e6, jc_n: 0.32, jc_C: 0.010, jc_m: 1.00, T_melt: 414.0, T_room: 293.0, Cp: 1090.0, mg_gamma0: 1.08, mg_c0: 2810.0, mg_s: 1.66,
        provenance: 'experimental', test_method: 'Pressed PETN (1.77 g/cm³) Unreacted Wedge & Gas-Gun Shock Hugoniot',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'Marsh, LASL Shock Hugoniot Data (1980); Dobratz UCRL-52997 (1985)'
    },
    'RDX (Unreacted)': {
        density: 1800.0, youngs_modulus: 15.0e9, poissons_ratio: 0.29, yield_stress: 42.0e6, hardening_modulus: 270.0e6, failure_strain: 0.03, tensile_failure_stress: 10.5e6,
        jc_A: 42.0e6, jc_B: 130.0e6, jc_n: 0.31, jc_C: 0.010, jc_m: 1.00, T_melt: 477.0, T_room: 293.0, Cp: 1070.0, mg_gamma0: 1.10, mg_c0: 2840.0, mg_s: 1.67,
        provenance: 'experimental', test_method: 'Pressed RDX (1.80 g/cm³) Unreacted Wedge & Plate Impact Shock Hugoniot',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'Marsh, LASL Shock Hugoniot Data (1980); Dobratz UCRL-52997 (1985)'
    },
    'TATB (Unreacted)': {
        density: 1930.0, youngs_modulus: 16.0e9, poissons_ratio: 0.27, yield_stress: 48.0e6, hardening_modulus: 320.0e6, failure_strain: 0.03, tensile_failure_stress: 11.5e6,
        jc_A: 48.0e6, jc_B: 145.0e6, jc_n: 0.29, jc_C: 0.010, jc_m: 1.00, T_melt: 623.0, T_room: 293.0, Cp: 990.0, mg_gamma0: 0.65, mg_c0: 2340.0, mg_s: 2.316,
        provenance: 'experimental', test_method: 'Pressed Pure TATB Unreacted Wedge & Gas-Gun Shock Hugoniot (Marsh 1980)',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'Marsh, LASL Shock Hugoniot Data (1980); Tarver et al. LLNL'
    },
    'Tetryl (Unreacted)': {
        density: 1730.0, youngs_modulus: 9.5e9, poissons_ratio: 0.32, yield_stress: 30.0e6, hardening_modulus: 190.0e6, failure_strain: 0.05, tensile_failure_stress: 7.5e6,
        jc_A: 30.0e6, jc_B: 95.0e6, jc_n: 0.34, jc_C: 0.010, jc_m: 1.00, T_melt: 402.0, T_room: 293.0, Cp: 1140.0, mg_gamma0: 1.02, mg_c0: 2730.0, mg_s: 1.63,
        provenance: 'experimental', test_method: 'Pressed Tetryl Unreacted Wedge Shock Hugoniot',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'Gibbs & Popolato, LASL Explosive Property Data (1980)'
    },
    'TNT (Unreacted)': {
        density: 1630.0, youngs_modulus: 6.0e9, poissons_ratio: 0.35, yield_stress: 20.0e6, hardening_modulus: 120.0e6, failure_strain: 0.07, tensile_failure_stress: 5.0e6,
        jc_A: 20.0e6, jc_B: 60.0e6, jc_n: 0.38, jc_C: 0.010, jc_m: 1.00, T_melt: 354.0, T_room: 293.0, Cp: 1260.0, mg_gamma0: 0.92, mg_c0: 2470.0, mg_s: 1.59,
        provenance: 'experimental', test_method: 'Cast/Pressed TNT (1.63 g/cm³) Unreacted Gas-Gun Shock Hugoniot',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'Marsh, LASL Shock Hugoniot Data (1980); Dobratz UCRL-52997 (1985)'
    },
    'Water Gel (Unreacted)': {
        density: 1300.0, youngs_modulus: 2.0e9, poissons_ratio: 0.40, yield_stress: 4.0e6, hardening_modulus: 20.0e6, failure_strain: 0.20, tensile_failure_stress: 0.8e6,
        jc_A: 4.0e6, jc_B: 15.0e6, jc_n: 0.45, jc_C: 0.020, jc_m: 1.00, T_melt: 373.0, T_room: 293.0, Cp: 1450.0, mg_gamma0: 0.65, mg_c0: 1900.0, mg_s: 1.42,
        provenance: 'hybrid', test_method: 'Aqueous Ammonium Nitrate Slurry / Water-Gel Unreacted Hugoniot',
        category: 'Energetic Solids & Unreacted Explosives', reference: 'Persson, Holmberg & Lee, Rock Blasting and Explosives Engineering (1994)'
    },

    // ---------------------------------------------------------
    // 6. Polymers & High-Performance Thermoplastics
    // ---------------------------------------------------------
    'Polycarbonate (Lexan)': {
        density: 1200.0, youngs_modulus: 2.38e9, poissons_ratio: 0.38, yield_stress: 75.0e6, hardening_modulus: 400.0e6, failure_strain: 0.60, tensile_failure_stress: 90.0e6,
        jc_A: 75.0e6, jc_B: 120.0e6, jc_n: 0.45, jc_C: 0.080, jc_m: 1.20, T_melt: 533.0, T_room: 293.0, Cp: 1250.0, mg_gamma0: 0.61, mg_c0: 2470.0, mg_s: 1.55,
        provenance: 'experimental', test_method: 'SHPB Compression/Tension & Taylor Impact Calibration (Dorogoy et al. 2011; Marsh 1980)',
        category: 'Polymers & High-Performance Thermoplastics', reference: 'Dorogoy et al., Int. J. Impact Eng. 38 (2011) 804-814; Marsh LASL (1980)'
    },
    'UHMWPE': {
        density: 970.0, youngs_modulus: 3.0e9, poissons_ratio: 0.42, yield_stress: 30.0e6, hardening_modulus: 250.0e6, failure_strain: 0.80, tensile_failure_stress: 120.0e6,
        jc_A: 30.0e6, jc_B: 80.0e6, jc_n: 0.50, jc_C: 0.090, jc_m: 1.10, T_melt: 408.0, T_room: 293.0, Cp: 1850.0, mg_gamma0: 1.64, mg_c0: 2901.0, mg_s: 1.481,
        provenance: 'experimental', test_method: 'High-Rate Tensile & LASL Polyethylene Plate Impact Hugoniot (Russell et al. 2013; Marsh 1980)',
        category: 'Polymers & High-Performance Thermoplastics', reference: 'Russell et al., Int. J. Impact Eng. 60 (2013) 1-9; Marsh LASL (1980)'
    },
    'PMMA (Acrylic / Plexiglas)': {
        density: 1186.0, youngs_modulus: 3.3e9, poissons_ratio: 0.35, yield_stress: 110.0e6, hardening_modulus: 300.0e6, failure_strain: 0.05, tensile_failure_stress: 70.0e6,
        jc_A: 110.0e6, jc_B: 150.0e6, jc_n: 0.40, jc_C: 0.050, jc_m: 1.00, T_melt: 433.0, T_room: 293.0, Cp: 1470.0, mg_gamma0: 0.97, mg_c0: 2598.0, mg_s: 1.516,
        provenance: 'experimental', test_method: 'SHPB Compression & LASL PMMA Shock Hugoniot (Richeton et al. 2006; Marsh 1980)',
        category: 'Polymers & High-Performance Thermoplastics', reference: 'Richeton et al., Int. J. Solids Struct. 43 (2006) 2318-2335; Marsh LASL (1980)'
    },
    'Nylon 6-6': {
        density: 1140.0, youngs_modulus: 2.8e9, poissons_ratio: 0.39, yield_stress: 85.0e6, hardening_modulus: 350.0e6, failure_strain: 0.40, tensile_failure_stress: 95.0e6,
        jc_A: 85.0e6, jc_B: 130.0e6, jc_n: 0.42, jc_C: 0.065, jc_m: 1.15, T_melt: 533.0, T_room: 293.0, Cp: 1670.0, mg_gamma0: 0.87, mg_c0: 2590.0, mg_s: 1.59,
        provenance: 'experimental', test_method: 'SHPB High-Rate Compression & LASL Polyamide Shock Hugoniot (Marsh 1980)',
        category: 'Polymers & High-Performance Thermoplastics', reference: 'Marsh, LASL Shock Hugoniot Data (1980); ASM Engineered Materials Handbook Vol. 2'
    },
    'PTFE (Teflon)': {
        density: 2150.0, youngs_modulus: 0.5e9, poissons_ratio: 0.46, yield_stress: 25.0e6, hardening_modulus: 100.0e6, failure_strain: 0.50, tensile_failure_stress: 35.0e6,
        jc_A: 25.0e6, jc_B: 60.0e6, jc_n: 0.50, jc_C: 0.100, jc_m: 1.00, T_melt: 600.0, T_room: 293.0, Cp: 970.0, mg_gamma0: 0.59, mg_c0: 1680.0, mg_s: 1.83,
        provenance: 'experimental', test_method: 'SHPB Compression & LASL PTFE Shock Hugoniot (Rae & Dattelbaum 2004; Marsh 1980)',
        category: 'Polymers & High-Performance Thermoplastics', reference: 'Rae & Dattelbaum, Polymer 45 (2004) 7615-7625; Marsh LASL (1980)'
    },
    'PEEK': {
        density: 1320.0, youngs_modulus: 4.0e9, poissons_ratio: 0.38, yield_stress: 100.0e6, hardening_modulus: 500.0e6, failure_strain: 0.30, tensile_failure_stress: 110.0e6,
        jc_A: 100.0e6, jc_B: 180.0e6, jc_n: 0.40, jc_C: 0.050, jc_m: 1.10, T_melt: 616.0, T_room: 293.0, Cp: 1340.0, mg_gamma0: 0.80, mg_c0: 2630.0, mg_s: 1.53,
        provenance: 'experimental', test_method: 'SHPB, Taylor Impact & Plate Impact Shock Hugoniot (Rae et al. 2007; Millett et al. 2005)',
        category: 'Polymers & High-Performance Thermoplastics', reference: 'Rae, Brown & Orler, Polymer 48 (2007) 598-615; Millett et al., J. Appl. Phys. 97 (2005)'
    },
    'Kevlar-Epoxy Composite': {
        density: 1400.0, youngs_modulus: 30.0e9, poissons_ratio: 0.25, yield_stress: 400.0e6, hardening_modulus: 1.0e9, failure_strain: 0.03, tensile_failure_stress: 600.0e6,
        jc_A: 400.0e6, jc_B: 300.0e6, jc_n: 0.30, jc_C: 0.020, jc_m: 1.00, T_melt: 773.0, T_room: 293.0, Cp: 1400.0, mg_gamma0: 0.90, mg_c0: 3150.0, mg_s: 1.45,
        provenance: 'hybrid', test_method: 'Aramid-Epoxy Laminate Planar Plate Impact & Ballistic Characterization',
        category: 'Polymers & High-Performance Thermoplastics', reference: 'Hiermaier et al., Int. J. Impact Eng. 20 (1997); DuPont Kevlar Ballistic Manual'
    },

    // ---------------------------------------------------------
    // 7. Technical Ceramics & Armor Glasses
    // ---------------------------------------------------------
    'Boron Carbide (B4C)': {
        density: 2510.0, youngs_modulus: 460.0e9, poissons_ratio: 0.17, yield_stress: 15.0e9, hardening_modulus: 10.0e9, failure_strain: 0.008, tensile_failure_stress: 400.0e6,
        jc_A: 15.0e9, jc_B: 5.0e9, jc_n: 0.20, jc_C: 0.005, jc_m: 1.00, T_melt: 3036.0, T_room: 293.0, Cp: 950.0, mg_gamma0: 1.50, mg_c0: 9710.0, mg_s: 1.15,
        jh2_sigma_hel: 15.4e9, jh2_p_hel: 8.71e9, jh2_t_max: 0.26e9, jh2_A: 0.927, jh2_N: 0.67, jh2_B: 0.70, jh2_M: 0.85, jh2_C: 0.005,
        jh2_D1: 0.001, jh2_D2: 0.50, jh2_K1: 233.0e9, jh2_K2: -593.0e9, jh2_K3: 2800.0e9, jh2_beta: 1.0,
        provenance: 'experimental', test_method: 'Plate Impact HEL, Spall & Ballistic Depth-of-Penetration JH-2 Calibration',
        category: 'Technical Ceramics & Armor Glasses', reference: 'Johnson & Holmquist, J. Appl. Phys. 85 (1999) 8060-8073; Holmquist & Johnson (2006)'
    },
    'Silicon Carbide (SiC)': {
        density: 3210.0, youngs_modulus: 410.0e9, poissons_ratio: 0.16, yield_stress: 11.7e9, hardening_modulus: 8.0e9, failure_strain: 0.010, tensile_failure_stress: 370.0e6,
        jc_A: 11.7e9, jc_B: 4.0e9, jc_n: 0.20, jc_C: 0.005, jc_m: 1.00, T_melt: 3000.0, T_room: 293.0, Cp: 670.0, mg_gamma0: 1.40, mg_c0: 8190.0, mg_s: 1.17,
        jh2_sigma_hel: 9.08e9, jh2_p_hel: 5.65e9, jh2_t_max: 0.37e9, jh2_A: 0.96, jh2_N: 0.65, jh2_B: 0.35, jh2_M: 1.00, jh2_C: 0.009,
        jh2_D1: 0.48, jh2_D2: 0.48, jh2_K1: 220.0e9, jh2_K2: 361.0e9, jh2_K3: 0.0, jh2_beta: 1.0,
        provenance: 'experimental', test_method: 'Plate Impact HEL & Ballistic JH-2 Calibration (SiC-B)',
        category: 'Technical Ceramics & Armor Glasses', reference: 'Holmquist & Johnson, J. Appl. Phys. 91 (2002); Cronin et al. (2003)'
    },
    'Alumina (Al2O3 - 99.5%)': {
        density: 3890.0, youngs_modulus: 370.0e9, poissons_ratio: 0.22, yield_stress: 3.5e9, hardening_modulus: 5.0e9, failure_strain: 0.012, tensile_failure_stress: 260.0e6,
        jc_A: 3.5e9, jc_B: 2.0e9, jc_n: 0.25, jc_C: 0.005, jc_m: 1.00, T_melt: 2345.0, T_room: 293.0, Cp: 880.0, mg_gamma0: 1.33, mg_c0: 7820.0, mg_s: 1.27,
        jh2_sigma_hel: 4.59e9, jh2_p_hel: 3.51e9, jh2_t_max: 0.26e9, jh2_A: 0.93, jh2_N: 0.60, jh2_B: 0.31, jh2_M: 0.60, jh2_C: 0.0,
        jh2_D1: 0.005, jh2_D2: 1.00, jh2_K1: 231.0e9, jh2_K2: -160.0e9, jh2_K3: 2774.0e9, jh2_beta: 1.0,
        provenance: 'experimental', test_method: 'Coors AD-995 Plate Impact HEL & Thick-Backing Penetration JH-2 Calibration',
        category: 'Technical Ceramics & Armor Glasses', reference: 'Anderson, Johnson & Holmquist, 15th Int. Symp. Ballistics (1995) AD-995 Alumina'
    },
    'Soda-Lime Glass': {
        density: 2500.0, youngs_modulus: 70.0e9, poissons_ratio: 0.23, yield_stress: 2.0e9, hardening_modulus: 1.0e9, failure_strain: 0.005, tensile_failure_stress: 80.0e6,
        jc_A: 2.0e9, jc_B: 1.0e9, jc_n: 0.30, jc_C: 0.005, jc_m: 1.00, T_melt: 1473.0, T_room: 293.0, Cp: 840.0, mg_gamma0: 0.40, mg_c0: 3860.0, mg_s: 1.40,
        jh2_sigma_hel: 4.54e9, jh2_p_hel: 2.92e9, jh2_t_max: 0.15e9, jh2_A: 0.93, jh2_N: 0.77, jh2_B: 0.088, jh2_M: 0.35, jh2_C: 0.003,
        jh2_D1: 0.053, jh2_D2: 0.85, jh2_K1: 45.4e9, jh2_K2: -138.0e9, jh2_K3: 290.0e9, jh2_beta: 1.0,
        provenance: 'experimental', test_method: 'Float Glass Plate Impact, Triaxial Compression & JH-2 Failure Calibration',
        category: 'Technical Ceramics & Armor Glasses', reference: 'Holmquist, Johnson & Lopatin, 15th Int. Symp. Ballistics (1995) Float Glass'
    },
    'Fused Silica Glass': {
        density: 2200.0, youngs_modulus: 72.0e9, poissons_ratio: 0.17, yield_stress: 3.0e9, hardening_modulus: 1.5e9, failure_strain: 0.006, tensile_failure_stress: 110.0e6,
        jc_A: 3.0e9, jc_B: 1.2e9, jc_n: 0.30, jc_C: 0.005, jc_m: 1.00, T_melt: 1983.0, T_room: 293.0, Cp: 740.0, mg_gamma0: 0.30, mg_c0: 4095.0, mg_s: 0.40,
        jh2_sigma_hel: 7.24e9, jh2_p_hel: 3.87e9, jh2_t_max: 0.11e9, jh2_A: 0.90, jh2_N: 0.75, jh2_B: 0.15, jh2_M: 0.45, jh2_C: 0.003,
        jh2_D1: 0.050, jh2_D2: 0.85, jh2_K1: 36.9e9, jh2_K2: -93.0e9, jh2_K3: 240.0e9, jh2_beta: 1.0,
        provenance: 'experimental', test_method: 'Fused Silica Gas-Gun Plate Impact HEL & Shock Hugoniot Calibration',
        category: 'Technical Ceramics & Armor Glasses', reference: 'Alexander et al., J. Appl. Phys. 104 (2008) 083503; Marsh LASL (1980)'
    },
    'Titanium Diboride (TiB2)': {
        density: 4520.0, youngs_modulus: 560.0e9, poissons_ratio: 0.11, yield_stress: 14.0e9, hardening_modulus: 9.0e9, failure_strain: 0.008, tensile_failure_stress: 450.0e6,
        jc_A: 14.0e9, jc_B: 5.0e9, jc_n: 0.20, jc_C: 0.005, jc_m: 1.00, T_melt: 3498.0, T_room: 293.0, Cp: 620.0, mg_gamma0: 1.60, mg_c0: 8900.0, mg_s: 1.15,
        jh2_sigma_hel: 14.85e9, jh2_p_hel: 7.10e9, jh2_t_max: 0.45e9, jh2_A: 0.93, jh2_N: 0.65, jh2_B: 0.40, jh2_M: 0.85, jh2_C: 0.005,
        jh2_D1: 0.015, jh2_D2: 0.70, jh2_K1: 239.3e9, jh2_K2: 300.0e9, jh2_K3: 0.0, jh2_beta: 1.0,
        provenance: 'experimental', test_method: 'Planar Shock Wave HEL, Spall & JH-2 Ceramic Armor Calibration',
        category: 'Technical Ceramics & Armor Glasses', reference: 'Grady, Mech. Mater. 29 (1998) 181-203; Dandekar & Benfanti, J. Appl. Phys. 73 (1993)'
    },

    // ---------------------------------------------------------
    // 8. Soft Materials, Bio-Surrogates & Composites
    // ---------------------------------------------------------
    'Ballistic Gelatin (10% 4°C)': {
        density: 1060.0, youngs_modulus: 0.05e6, poissons_ratio: 0.499, yield_stress: 0.015e6, hardening_modulus: 0.05e6, failure_strain: 1.50, tensile_failure_stress: 0.15e6,
        jc_A: 0.015e6, jc_B: 0.05e6, jc_n: 0.50, jc_C: 0.100, jc_m: 1.00, T_melt: 310.0, T_room: 277.15, Cp: 4180.0, mg_gamma0: 0.10, mg_c0: 1480.0, mg_s: 1.92,
        provenance: 'experimental', test_method: 'FBI/Fackler 10% w/w 250-Bloom Ordnance Gelatin @ 4°C BB Calibration & Shock Hugoniot',
        category: 'Soft Materials, Bio-Surrogates & Composites', reference: 'Fackler & Malinowski, J. Trauma 25 (1985); Cronin & Falzon, J. Mech. Behav. Biomed. Mater. 3 (2010)'
    },
    'Ballistic Gelatin (20% 4°C)': {
        density: 1100.0, youngs_modulus: 0.15e6, poissons_ratio: 0.499, yield_stress: 0.035e6, hardening_modulus: 0.10e6, failure_strain: 1.20, tensile_failure_stress: 0.35e6,
        jc_A: 0.035e6, jc_B: 0.10e6, jc_n: 0.50, jc_C: 0.100, jc_m: 1.00, T_melt: 315.0, T_room: 277.15, Cp: 4100.0, mg_gamma0: 0.12, mg_c0: 1520.0, mg_s: 1.90,
        provenance: 'experimental', test_method: 'NATO 20% w/w 250-Bloom Ordnance Gelatin @ 4°C Polymeric SHPB & Penetration Calibration',
        category: 'Soft Materials, Bio-Surrogates & Composites', reference: 'Jussila, Forensic Sci. Int. 141 (2004) 91-98; Shepherd et al. (2009)'
    },
    'Silicone Gel / Soft Tissue Surrogate': {
        density: 980.0, youngs_modulus: 0.08e6, poissons_ratio: 0.499, yield_stress: 0.020e6, hardening_modulus: 0.06e6, failure_strain: 2.00, tensile_failure_stress: 0.20e6,
        jc_A: 0.020e6, jc_B: 0.06e6, jc_n: 0.50, jc_C: 0.120, jc_m: 1.00, T_melt: 500.0, T_room: 293.0, Cp: 1500.0, mg_gamma0: 0.25, mg_c0: 1350.0, mg_s: 1.80,
        provenance: 'experimental', test_method: 'Polymeric SHPB & Indentation Characterization of Sylgard/PDMS Tissue Simulant',
        category: 'Soft Materials, Bio-Surrogates & Composites', reference: 'Sparks et al., J. Mech. Behav. Biomed. Mater. 42 (2015)'
    },
    'Hydrogel / Soft Polymer (Tissue Simulant)': {
        density: 1020.0, youngs_modulus: 0.10e6, poissons_ratio: 0.499, yield_stress: 0.025e6, hardening_modulus: 0.08e6, failure_strain: 1.80, tensile_failure_stress: 0.25e6,
        jc_A: 0.025e6, jc_B: 0.08e6, jc_n: 0.50, jc_C: 0.100, jc_m: 1.00, T_melt: 360.0, T_room: 293.0, Cp: 3800.0, mg_gamma0: 0.15, mg_c0: 1450.0, mg_s: 1.90,
        provenance: 'experimental', test_method: 'PVA Cryogel Unconfined Compression & Acoustic Impedance Characterization',
        category: 'Soft Materials, Bio-Surrogates & Composites', reference: 'Stammen et al., Biomaterials 22 (2001) 799-806'
    },
    'Water (Hydrodynamic Shock)': {
        density: 1000.0, youngs_modulus: 2.2e9, poissons_ratio: 0.499, yield_stress: 0.0, hardening_modulus: 0.0, failure_strain: 5.00, tensile_failure_stress: 0.0,
        jc_A: 0.0, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 273.15, T_room: 293.0, Cp: 4184.0, mg_gamma0: 0.10, mg_c0: 1480.0, mg_s: 1.92,
        provenance: 'experimental', test_method: 'Planar Shock Wave Hugoniot in Liquid Water (Rice & Walsh 1957; Marsh 1980)',
        category: 'Soft Materials, Bio-Surrogates & Composites', reference: 'Rice & Walsh, J. Chem. Phys. 26 (1957) 824-830; Marsh LASL (1980)'
    },
    'Al-PTFE Reactive Material': {
        density: 2270.0, youngs_modulus: 1.2e9, poissons_ratio: 0.40, yield_stress: 35.0e6, hardening_modulus: 120.0e6, failure_strain: 0.30, tensile_failure_stress: 45.0e6,
        jc_A: 35.0e6, jc_B: 80.0e6, jc_n: 0.45, jc_C: 0.050, jc_m: 1.00, T_melt: 600.0, T_room: 293.0, Cp: 940.0, mg_gamma0: 0.80, mg_c0: 2300.0, mg_s: 1.65,
        provenance: 'experimental', test_method: '26.5/73.5 Al/PTFE Cold-Isostatic-Pressed SHPB & Taylor Anvil Calibration',
        category: 'Soft Materials, Bio-Surrogates & Composites', reference: 'Cai et al., Appl. Phys. Lett. 92 (2008) 031903; Raftenberg et al. (2008)'
    },
    'Al-Al2O3 MMC': {
        density: 3000.0, youngs_modulus: 110.0e9, poissons_ratio: 0.30, yield_stress: 450.0e6, hardening_modulus: 800.0e6, failure_strain: 0.08, tensile_failure_stress: 520.0e6,
        jc_A: 450.0e6, jc_B: 500.0e6, jc_n: 0.35, jc_C: 0.005, jc_m: 1.20, T_melt: 925.0, T_room: 293.0, Cp: 880.0, mg_gamma0: 1.60, mg_c0: 5600.0, mg_s: 1.35,
        provenance: 'experimental', test_method: '6061-Al / 20 vol% Al2O3 Particulate MMC SHPB & Plate Impact Calibration',
        category: 'Soft Materials, Bio-Surrogates & Composites', reference: 'Lloyd, Int. Mater. Rev. 39 (1994) 1-23; Yadav et al., Acta Metall. Mater. 43 (1995)'
    },

    // ---------------------------------------------------------
    // 9. Linear Elastic Presets
    // ---------------------------------------------------------
    'Aluminum 6061-T6 (Elastic)': {
        density: 2700.0, youngs_modulus: 68.9e9, poissons_ratio: 0.33, yield_stress: 324.0e6, hardening_modulus: 400.0e6, failure_strain: 0.17, tensile_failure_stress: 310.0e6,
        jc_A: 324.0e6, jc_B: 114.0e6, jc_n: 0.42, jc_C: 0.002, jc_m: 1.34, T_melt: 925.0, T_room: 293.0, Cp: 896.0, mg_gamma0: 1.97, mg_c0: 5240.0, mg_s: 1.40,
        provenance: 'experimental', test_method: 'Ultrasonic Pulse-Echo & ASTM E111 Elastic Modulus Calibration (MIL-HDBK-5J)',
        category: 'Linear Elastic Presets', reference: 'MIL-HDBK-5J Metallic Materials Data; Lesuer et al. (2001)'
    },
    'Titanium Ti-6Al-4V (Elastic)': {
        density: 4430.0, youngs_modulus: 113.8e9, poissons_ratio: 0.342, yield_stress: 1098.0e6, hardening_modulus: 1092.0e6, failure_strain: 0.14, tensile_failure_stress: 1170.0e6,
        jc_A: 1098.0e6, jc_B: 1092.0e6, jc_n: 0.93, jc_C: 0.014, jc_m: 1.10, T_melt: 1878.0, T_room: 293.0, Cp: 526.0, mg_gamma0: 1.23, mg_c0: 5130.0, mg_s: 1.028,
        provenance: 'experimental', test_method: 'Ultrasonic Pulse-Echo & ASTM E111 Elastic Modulus Calibration (MIL-HDBK-5J)',
        category: 'Linear Elastic Presets', reference: 'MIL-HDBK-5J / Aerospace Structural Metals Handbook; Lesuer (2000)'
    },
    'Structural Concrete C30 (Elastic)': {
        density: 2400.0, youngs_modulus: 32.0e9, poissons_ratio: 0.18, yield_stress: 30.0e6, hardening_modulus: 0.0, failure_strain: 0.0035, tensile_failure_stress: 3.0e6,
        jc_A: 30.0e6, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 1800.0, T_room: 293.0, Cp: 880.0, mg_gamma0: 0.85, mg_c0: 2500.0, mg_s: 1.25,
        provenance: 'experimental', test_method: 'EN 12390-13 Secant Modulus of Elasticity in Compression (C30/37)',
        category: 'Linear Elastic Presets', reference: 'Eurocode 2 EN 1992-1-1: Design of Concrete Structures'
    },
    'Tempered Glass (Elastic)': {
        density: 2500.0, youngs_modulus: 70.0e9, poissons_ratio: 0.22, yield_stress: 2.0e9, hardening_modulus: 0.0, failure_strain: 0.005, tensile_failure_stress: 80.0e6,
        jc_A: 2.0e9, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 1473.0, T_room: 293.0, Cp: 840.0, mg_gamma0: 0.40, mg_c0: 3860.0, mg_s: 1.40,
        provenance: 'experimental', test_method: 'EN 12150 Thermally Toughened Soda-Lime Silicate Safety Glass Flexural Calibration',
        category: 'Linear Elastic Presets', reference: 'EN 12150-1 / Pilkington Technical Glass Data; Holmquist et al. (1995)'
    },


    // ---------------------------------------------------------
    // 11. JWL Programmed Burn Presets (Mie-Grüneisen Solid + JWL Products)
    // ---------------------------------------------------------
    'C-4 (Composition C-4) - JWL Programmed Burn': {
        density: 1601.0, youngs_modulus: 1.5e9, poissons_ratio: 0.38, yield_stress: 2.0e6, hardening_modulus: 20.0e6, failure_strain: 0.15, tensile_failure_stress: 0.8e6,
        jc_A: 2.0e6, jc_B: 10.0e6, jc_n: 0.40, jc_C: 0.02, jc_m: 1.0, T_melt: 477.0, T_room: 293.0, Cp: 1200.0, mg_gamma0: 1.10, mg_c0: 2400.0, mg_s: 1.58,
        det_vel: 8193.0, detonation_energy: 5.621e6, burn_zone_cells: 4, tau_burn_min: 1.0e-7,
        jwl_A: 609.77e9, jwl_B: 12.95e9, jwl_R1: 4.50, jwl_R2: 1.40, jwl_omega: 0.25,
        afterburn_enabled: true, afterburn_energy: 8.58e6, afterburn_fuel_fraction: 0.28, afterburn_stoich_ratio: 2.50, afterburn_ignition_temp: 600.0, afterburn_tau_chem: 1.2e-5, afterburn_c_mix: 50.0, afterburn_provenance: 'real_calibrated',
        provenance: 'experimental', reference: 'LLNL Explosives Handbook UCRL-52997 / Dobratz (1985)',
        test_method: 'Cylinder Expansion Test (1-inch & 2-inch) + Plate Impact Hugoniot',
        solid_model: 'Mie-Grüneisen Shock Reactant', burn_model: 'Programmed Wavefront Burn', product_model: 'JWL Product Gas',
        category: 'JWL Programmed Burn Presets'
    },
    'TNT (Trinitrotoluene) - JWL Programmed Burn': {
        density: 1630.0, youngs_modulus: 6.0e9, poissons_ratio: 0.35, yield_stress: 20.0e6, hardening_modulus: 120.0e6, failure_strain: 0.07, tensile_failure_stress: 5.0e6,
        jc_A: 20.0e6, jc_B: 60.0e6, jc_n: 0.38, jc_C: 0.01, jc_m: 1.0, T_melt: 354.0, T_room: 293.0, Cp: 1260.0, mg_gamma0: 0.92, mg_c0: 2470.0, mg_s: 1.59,
        det_vel: 6930.0, detonation_energy: 4.294e6, burn_zone_cells: 4, tau_burn_min: 1.0e-7,
        jwl_A: 371.2e9, jwl_B: 3.231e9, jwl_R1: 4.15, jwl_R2: 0.95, jwl_omega: 0.30,
        afterburn_enabled: true, afterburn_energy: 1.071e7, afterburn_fuel_fraction: 0.35, afterburn_stoich_ratio: 2.67, afterburn_ignition_temp: 600.0, afterburn_tau_chem: 1.0e-5, afterburn_c_mix: 50.0, afterburn_provenance: 'real_calibrated',
        provenance: 'experimental', reference: 'LLNL Explosives Handbook UCRL-52997 / Dobratz (1985)',
        test_method: 'Cylinder Expansion Test (1-inch & 2-inch) + Plate Impact Hugoniot',
        solid_model: 'Mie-Grüneisen Shock Reactant', burn_model: 'Programmed Wavefront Burn', product_model: 'JWL Product Gas',
        category: 'JWL Programmed Burn Presets'
    },
    'Composition B (Comp B) - JWL Programmed Burn': {
        density: 1717.0, youngs_modulus: 7.2e9, poissons_ratio: 0.34, yield_stress: 35.0e6, hardening_modulus: 70.0e6, failure_strain: 0.15, tensile_failure_stress: 40.0e6,
        jc_A: 35.0e6, jc_B: 70.0e6, jc_n: 0.30, jc_C: 0.01, jc_m: 1.0, T_melt: 354.0, T_room: 293.0, Cp: 1050.0, mg_gamma0: 0.72, mg_c0: 2450.0, mg_s: 1.95,
        det_vel: 7980.0, detonation_energy: 4.95e6, burn_zone_cells: 4, tau_burn_min: 1.0e-7,
        jwl_A: 524.2e9, jwl_B: 7.678e9, jwl_R1: 4.20, jwl_R2: 1.10, jwl_omega: 0.34,
        afterburn_enabled: true, afterburn_energy: 8.31e6, afterburn_fuel_fraction: 0.26, afterburn_stoich_ratio: 2.40, afterburn_ignition_temp: 600.0, afterburn_tau_chem: 1.0e-5, afterburn_c_mix: 50.0, afterburn_provenance: 'real_calibrated',
        provenance: 'experimental', reference: 'LLNL Explosives Handbook UCRL-52997 / Dobratz (1985)',
        test_method: 'Cylinder Expansion Test (1-inch & 2-inch) + Plate Impact Hugoniot',
        solid_model: 'Mie-Grüneisen Shock Reactant', burn_model: 'Programmed Wavefront Burn', product_model: 'JWL Product Gas',
        category: 'JWL Programmed Burn Presets'
    },
    'PETN (Pentaerythritol Tetranitrate) - JWL Programmed Burn': {
        density: 1770.0, youngs_modulus: 14.0e9, poissons_ratio: 0.29, yield_stress: 40.0e6, hardening_modulus: 250.0e6, failure_strain: 0.03, tensile_failure_stress: 10.0e6,
        jc_A: 40.0e6, jc_B: 125.0e6, jc_n: 0.32, jc_C: 0.01, jc_m: 1.0, T_melt: 414.0, T_room: 293.0, Cp: 1090.0, mg_gamma0: 1.08, mg_c0: 2810.0, mg_s: 1.66,
        det_vel: 8300.0, detonation_energy: 5.706e6, burn_zone_cells: 4, tau_burn_min: 1.0e-7,
        jwl_A: 617e9, jwl_B: 16.926e9, jwl_R1: 4.40, jwl_R2: 1.20, jwl_omega: 0.25,
        afterburn_enabled: true, afterburn_energy: 2.00e6, afterburn_fuel_fraction: 0.08, afterburn_stoich_ratio: 1.50, afterburn_ignition_temp: 600.0, afterburn_tau_chem: 1.0e-5, afterburn_c_mix: 50.0, afterburn_provenance: 'real_calibrated',
        provenance: 'experimental', reference: 'LLNL Explosives Handbook UCRL-52997',
        test_method: 'Cylinder Expansion Test (1-inch) + Laser Velocimetry',
        solid_model: 'Mie-Grüneisen Shock Reactant', burn_model: 'Programmed Wavefront Burn', product_model: 'JWL Product Gas',
        category: 'JWL Programmed Burn Presets'
    },
    'HMX (Octogen) - JWL Programmed Burn': {
        density: 1891.0, youngs_modulus: 18.0e9, poissons_ratio: 0.28, yield_stress: 55.0e6, hardening_modulus: 350.0e6, failure_strain: 0.02, tensile_failure_stress: 14.0e6,
        jc_A: 55.0e6, jc_B: 160.0e6, jc_n: 0.28, jc_C: 0.01, jc_m: 1.0, T_melt: 550.0, T_room: 293.0, Cp: 1050.0, mg_gamma0: 1.15, mg_c0: 2900.0, mg_s: 1.70,
        det_vel: 9110.0, detonation_energy: 5.553e6, burn_zone_cells: 4, tau_burn_min: 1.0e-7,
        jwl_A: 778.3e9, jwl_B: 7.071e9, jwl_R1: 4.20, jwl_R2: 1.00, jwl_omega: 0.30,
        afterburn_enabled: false, afterburn_energy: 0.0, afterburn_fuel_fraction: 0.0, afterburn_stoich_ratio: 0.0, afterburn_ignition_temp: 0.0, afterburn_tau_chem: 0.0, afterburn_c_mix: 0.0, afterburn_provenance: 'zero_no_data',
        provenance: 'experimental', reference: 'LLNL Explosives Handbook UCRL-52997',
        test_method: 'Cylinder Expansion Test + Gas Gun Shock Hugoniot',
        solid_model: 'Mie-Grüneisen Shock Reactant', burn_model: 'Programmed Wavefront Burn', product_model: 'JWL Product Gas',
        category: 'JWL Programmed Burn Presets'
    },
    'RDX (Hexogen) - JWL Programmed Burn': {
        // HYBRID FIT (not a published set): LLNL Explosives Handbook UCRL-52997 has no pure-RDX JWL. A,B were solved so the CJ state matches handbook D(1.80 g/cc) = 8775 m/s (interpolated from D = 8.70 at 1.77 and 8.80 at 1.81 km/s) and Pcj = 35.0 GPa (handbook measured 33.8 GPa at 1.767 g/cc, scaled by rho*D^2). E0 = 10.1 GPa comes from cylinder-energy similarity to PETN/Cyclotol (RDX Ecyl 1.60 MJ/kg). R1,R2,omega are the mean of the neighbouring handbook sets (PETN, HMX, C-4, Cyclotol). The cylinder test does not pin B/R2/omega: alternative fits fall within about 5% in released energy.
        density: 1800.0, youngs_modulus: 15.0e9, poissons_ratio: 0.29, yield_stress: 42.0e6, hardening_modulus: 270.0e6, failure_strain: 0.03, tensile_failure_stress: 10.5e6,
        jc_A: 42.0e6, jc_B: 130.0e6, jc_n: 0.31, jc_C: 0.01, jc_m: 1.0, T_melt: 477.0, T_room: 293.0, Cp: 1070.0, mg_gamma0: 1.10, mg_c0: 2840.0, mg_s: 1.67,
        det_vel: 8775.0, detonation_energy: 5.611e6, burn_zone_cells: 4, tau_burn_min: 1.0e-7,
        jwl_A: 799.9e9, jwl_B: 7.59e9, jwl_R1: 4.40, jwl_R2: 1.20, jwl_omega: 0.30,
        afterburn_enabled: true, afterburn_energy: 5.60e6, afterburn_fuel_fraction: 0.18, afterburn_stoich_ratio: 2.10, afterburn_ignition_temp: 850.0, afterburn_tau_chem: 1.0e-5, afterburn_c_mix: 50.0, afterburn_provenance: 'real_calibrated',
        provenance: 'hybrid', reference: 'Fitted to LLNL Explosives Handbook UCRL-52997 RDX D, Pcj and cylinder-energy data (see comment)',
        test_method: 'CJ-constrained JWL fit to handbook D, Pcj and Ecyl',
        solid_model: 'Mie-Grüneisen Shock Reactant', burn_model: 'Programmed Wavefront Burn', product_model: 'JWL Product Gas',
        category: 'JWL Programmed Burn Presets'
    },
    'PBX 9404 (HMX/NC 94/3) - JWL Programmed Burn': {
        density: 1840.0, youngs_modulus: 9.5e9, poissons_ratio: 0.34, yield_stress: 45.0e6, hardening_modulus: 150.0e6, failure_strain: 0.05, tensile_failure_stress: 12.0e6,
        jc_A: 45.0e6, jc_B: 120.0e6, jc_n: 0.30, jc_C: 0.01, jc_m: 1.0, T_melt: 550.0, T_room: 293.0, Cp: 1100.0, mg_gamma0: 0.88, mg_c0: 2430.0, mg_s: 1.88,
        det_vel: 8800.0, detonation_energy: 5.543e6, burn_zone_cells: 4, tau_burn_min: 1.0e-7,
        jwl_A: 852.4e9, jwl_B: 18.02e9, jwl_R1: 4.60, jwl_R2: 1.30, jwl_omega: 0.38,
        afterburn_enabled: false, afterburn_energy: 0.0, afterburn_fuel_fraction: 0.0, afterburn_stoich_ratio: 0.0, afterburn_ignition_temp: 0.0, afterburn_tau_chem: 0.0, afterburn_c_mix: 0.0, afterburn_provenance: 'zero_no_data',
        provenance: 'experimental', reference: 'Lee & Tarver (1980) / LLNL Explosives Handbook',
        test_method: 'Cylinder Expansion Test + Manganin Gauge Shock Data',
        solid_model: 'Mie-Grüneisen Shock Reactant', burn_model: 'Programmed Wavefront Burn', product_model: 'JWL Product Gas',
        category: 'JWL Programmed Burn Presets'
    },
    'PBX 9501 (HMX/Estane 95/5) - JWL Programmed Burn': {
        density: 1840.0, youngs_modulus: 9.0e9, poissons_ratio: 0.35, yield_stress: 45.0e6, hardening_modulus: 90.0e6, failure_strain: 0.10, tensile_failure_stress: 55.0e6,
        jc_A: 45.0e6, jc_B: 90.0e6, jc_n: 0.30, jc_C: 0.01, jc_m: 1.0, T_melt: 550.0, T_room: 293.0, Cp: 1080.0, mg_gamma0: 0.68, mg_c0: 2600.0, mg_s: 1.90,
        det_vel: 8800.0, detonation_energy: 5.543e6, burn_zone_cells: 4, tau_burn_min: 1.0e-7,
        jwl_A: 852.4e9, jwl_B: 18.02e9, jwl_R1: 4.55, jwl_R2: 1.30, jwl_omega: 0.38,
        afterburn_enabled: false, afterburn_energy: 0.0, afterburn_fuel_fraction: 0.0, afterburn_stoich_ratio: 0.0, afterburn_ignition_temp: 0.0, afterburn_tau_chem: 0.0, afterburn_c_mix: 0.0, afterburn_provenance: 'zero_no_data',
        provenance: 'experimental', reference: 'Gibbs & Popolato (1980) LASL Explosive Property Data',
        test_method: 'Cylinder Expansion Test (1-inch & 2-inch) + Gas Gun',
        solid_model: 'Mie-Grüneisen Shock Reactant', burn_model: 'Programmed Wavefront Burn', product_model: 'JWL Product Gas',
        category: 'JWL Programmed Burn Presets'
    },
    'PBX 9502 (TATB/Kel-F 95/5) - JWL Programmed Burn': {
        density: 1895.0, youngs_modulus: 10.0e9, poissons_ratio: 0.35, yield_stress: 50.0e6, hardening_modulus: 100.0e6, failure_strain: 0.10, tensile_failure_stress: 60.0e6,
        jc_A: 50.0e6, jc_B: 100.0e6, jc_n: 0.30, jc_C: 0.01, jc_m: 1.0, T_melt: 623.0, T_room: 293.0, Cp: 1000.0, mg_gamma0: 0.65, mg_c0: 2050.0, mg_s: 2.12,
        det_vel: 7710.0, detonation_energy: 3.731e6, burn_zone_cells: 4, tau_burn_min: 1.0e-7,
        // LLNL Explosives Handbook (UCRL-52997) Table 8-7, PBX-9502, rho0 1.895, CJ P = 30.2 GPa, JWL E0 = 7.07 GPa (= detonation_energy * rho)
        jwl_A: 460.3e9, jwl_B: 9.114e9, jwl_R1: 4.00, jwl_R2: 1.70, jwl_omega: 0.48,
        afterburn_enabled: false, afterburn_energy: 0.0, afterburn_fuel_fraction: 0.0, afterburn_stoich_ratio: 0.0, afterburn_ignition_temp: 0.0, afterburn_tau_chem: 0.0, afterburn_c_mix: 0.0, afterburn_provenance: 'zero_no_data',
        provenance: 'experimental', reference: 'Bahl et al. (1998) / LLNL Explosives Handbook',
        test_method: 'Cylinder Expansion Test + Embedded Gauges',
        solid_model: 'Mie-Grüneisen Shock Reactant', burn_model: 'Programmed Wavefront Burn', product_model: 'JWL Product Gas',
        category: 'JWL Programmed Burn Presets'
    },
    'EDC37 (CREST Reactive Burn)': {
        density: 1844.5, youngs_modulus: 9.0e9, poissons_ratio: 0.35, yield_stress: 45.0e6, hardening_modulus: 90.0e6, failure_strain: 0.10, tensile_failure_stress: 55.0e6,
        jc_A: 45.0e6, jc_B: 90.0e6, jc_n: 0.30, jc_C: 0.01, jc_m: 1.0, T_melt: 550.0, T_room: 293.0, Cp: 1080.0, mg_gamma0: 0.68, mg_c0: 2600.0, mg_s: 1.90,
        det_vel: 8769.3, detonation_energy: 7.19557e6, burn_zone_cells: 4, tau_burn_min: 1.0e-7,
        jwl_A: 664.2021e9, jwl_B: 22.82927e9, jwl_R1: 4.25, jwl_R2: 1.825, jwl_omega: 0.25,
        davis_rho0: 1844.5, davis_cv: 917.0, davis_t0: 293.0, davis_q_det: 7.19557e6,
        crest_awe_K0s: 14.24525e9, crest_awe_A1: 2.417494, crest_awe_A2: 2.208027, crest_awe_A3: 0.0, crest_awe_B1: 0.0, crest_awe_B2: 0.0, crest_awe_B3: 0.0, crest_awe_fc: 0.0, crest_awe_delta: 0.0, crest_awe_Gamma1: 32.33557, crest_awe_Gamma2: 3.596933, crest_awe_gamma00: 0.4, crest_awe_m: 2.0, crest_awe_c0: 2.0e8, crest_awe_c1: 2.0, crest_awe_c2: 2.2e8, crest_awe_c3: 2.5, crest_awe_c6: 0.0, crest_awe_c8: 1.6e-4, crest_awe_c9: 1.0, crest_awe_c10: 4.0e5, crest_awe_c11: 1.8, crest_awe_c12: 0.0, crest_awe_c13: 0.0,
        afterburn_enabled: false, afterburn_energy: 0.0, afterburn_fuel_fraction: 0.0, afterburn_stoich_ratio: 0.0, afterburn_ignition_temp: 0.0, afterburn_tau_chem: 0.0, afterburn_c_mix: 0.0, afterburn_provenance: 'zero_no_data',
        provenance: 'experimental', reference: 'EDC37 (91% HMX / 9% binder): Handley, 13th Int. Detonation Symp. (2006) Table 2; Cartwright, PhD Thesis, Univ. of Leeds (2016) Table 3.1. Shear/strength values are generic HMX-PBX values, not part of the CREST calibration.',
        test_method: 'AWE CREST calibration vs. embedded-gauge / run-to-detonation data (Handley 2006; Cartwright 2016)',
        solid_model: 'Davis Solid Reactant', burn_model: 'CREST Entropy', product_model: 'JWL Product Gas',
        category: 'CREST Reactive Burn Presets'
    },
    'PBX 9502 (CREST Reactive Burn)': {
        density: 1890.0, youngs_modulus: 10.0e9, poissons_ratio: 0.35, yield_stress: 50.0e6, hardening_modulus: 100.0e6, failure_strain: 0.10, tensile_failure_stress: 60.0e6,
        jc_A: 45.0e6, jc_B: 90.0e6, jc_n: 0.30, jc_C: 0.01, jc_m: 1.0, T_melt: 550.0, T_room: 293.0, Cp: 1000.0, mg_gamma0: 0.65, mg_c0: 2050.0, mg_s: 2.12,
        det_vel: 7597.4, detonation_energy: 3.73e6, burn_zone_cells: 4, tau_burn_min: 1.0e-7,
        jwl_A: 460.3e9, jwl_B: 9.544e9, jwl_R1: 3.903, jwl_R2: 1.659, jwl_omega: 0.48,
        davis_rho0: 1942.0, davis_cv: 1000.0, davis_t0: 293.0, davis_q_det: 3.73e6,
        crest_awe_K0s: 9.0314021e9, crest_awe_A1: 0.246257, crest_awe_A2: 11.44221, crest_awe_A3: 0.0, crest_awe_B1: 16.8477, crest_awe_B2: 6.534913, crest_awe_B3: 0.0, crest_awe_fc: 0.05, crest_awe_delta: 0.021322, crest_awe_Gamma1: 126.4052, crest_awe_Gamma2: 6.554447, crest_awe_gamma00: 0.4, crest_awe_m: 2.0, crest_awe_c0: 2.0e7, crest_awe_c1: 2.5, crest_awe_c2: 8.0e6, crest_awe_c3: 2.5, crest_awe_c6: 1.8e12, crest_awe_c8: 0.0, crest_awe_c9: 1.0, crest_awe_c10: 3.0e13, crest_awe_c11: 1.25, crest_awe_c12: 5.0, crest_awe_c13: 0.0012,
        afterburn_enabled: false, afterburn_energy: 0.0, afterburn_fuel_fraction: 0.0, afterburn_stoich_ratio: 0.0, afterburn_ignition_temp: 0.0, afterburn_tau_chem: 0.0, afterburn_c_mix: 0.0, afterburn_provenance: 'zero_no_data',
        provenance: 'experimental', reference: 'PBX 9502 (95% TATB / 5% Kel-F): Cartwright, PhD Thesis, Univ. of Leeds (2016) Table 3.1. Shear/strength values are generic TATB-PBX values, not part of the CREST calibration.',
        test_method: 'AWE CREST calibration vs. embedded-gauge / run-to-detonation data (Handley 2006; Cartwright 2016)',
        solid_model: 'Davis Solid Reactant', burn_model: 'CREST Entropy', product_model: 'JWL Product Gas',
        category: 'CREST Reactive Burn Presets'
    },
    'LX-04 (HMX/Viton 85/15) - JWL Programmed Burn': {
        density: 1865.0, youngs_modulus: 8.5e9, poissons_ratio: 0.36, yield_stress: 38.0e6, hardening_modulus: 95.0e6, failure_strain: 0.08, tensile_failure_stress: 10.0e6,
        jc_A: 38.0e6, jc_B: 100.0e6, jc_n: 0.30, jc_C: 0.01, jc_m: 1.0, T_melt: 550.0, T_room: 293.0, Cp: 1120.0, mg_gamma0: 0.85, mg_c0: 2450.0, mg_s: 1.85,
        det_vel: 8470.0, detonation_energy: 5.094e6, burn_zone_cells: 4, tau_burn_min: 1.0e-7,
        jwl_A: 836.4e9, jwl_B: 12.98e9, jwl_R1: 4.62, jwl_R2: 1.25, jwl_omega: 0.42,
        afterburn_enabled: false, afterburn_energy: 0.0, afterburn_fuel_fraction: 0.0, afterburn_stoich_ratio: 0.0, afterburn_ignition_temp: 0.0, afterburn_tau_chem: 0.0, afterburn_c_mix: 0.0, afterburn_provenance: 'zero_no_data',
        provenance: 'experimental', reference: 'LLNL Explosives Handbook UCRL-52997',
        test_method: 'Cylinder Expansion Test (1-inch)',
        solid_model: 'Mie-Grüneisen Shock Reactant', burn_model: 'Programmed Wavefront Burn', product_model: 'JWL Product Gas',
        category: 'JWL Programmed Burn Presets'
    },
    'LX-10 (HMX/Viton 95/5) - JWL Programmed Burn': {
        density: 1865.0, youngs_modulus: 9.2e9, poissons_ratio: 0.35, yield_stress: 42.0e6, hardening_modulus: 110.0e6, failure_strain: 0.07, tensile_failure_stress: 11.0e6,
        jc_A: 42.0e6, jc_B: 110.0e6, jc_n: 0.30, jc_C: 0.01, jc_m: 1.0, T_melt: 550.0, T_room: 293.0, Cp: 1090.0, mg_gamma0: 0.90, mg_c0: 2500.0, mg_s: 1.82,
        det_vel: 8820.0, detonation_energy: 5.576e6, burn_zone_cells: 4, tau_burn_min: 1.0e-7,
        jwl_A: 880.7e9, jwl_B: 18.36e9, jwl_R1: 4.62, jwl_R2: 1.32, jwl_omega: 0.38,
        afterburn_enabled: false, afterburn_energy: 0.0, afterburn_fuel_fraction: 0.0, afterburn_stoich_ratio: 0.0, afterburn_ignition_temp: 0.0, afterburn_tau_chem: 0.0, afterburn_c_mix: 0.0, afterburn_provenance: 'zero_no_data',
        provenance: 'experimental', reference: 'LLNL Explosives Handbook UCRL-52997',
        test_method: 'Cylinder Expansion Test (1-inch & 2-inch)',
        solid_model: 'Mie-Grüneisen Shock Reactant', burn_model: 'Programmed Wavefront Burn', product_model: 'JWL Product Gas',
        category: 'JWL Programmed Burn Presets'
    },
    'LX-14 (HMX/Estane 95.5/4.5) - JWL Programmed Burn': {
        density: 1835.0, youngs_modulus: 9.0e9, poissons_ratio: 0.35, yield_stress: 44.0e6, hardening_modulus: 95.0e6, failure_strain: 0.09, tensile_failure_stress: 12.0e6,
        jc_A: 44.0e6, jc_B: 105.0e6, jc_n: 0.30, jc_C: 0.01, jc_m: 1.0, T_melt: 550.0, T_room: 293.0, Cp: 1080.0, mg_gamma0: 0.88, mg_c0: 2550.0, mg_s: 1.86,
        det_vel: 8800.0, detonation_energy: 5.559e6, burn_zone_cells: 4, tau_burn_min: 1.0e-7,
        jwl_A: 826.1e9, jwl_B: 17.24e9, jwl_R1: 4.55, jwl_R2: 1.32, jwl_omega: 0.38,
        afterburn_enabled: false, afterburn_energy: 0.0, afterburn_fuel_fraction: 0.0, afterburn_stoich_ratio: 0.0, afterburn_ignition_temp: 0.0, afterburn_tau_chem: 0.0, afterburn_c_mix: 0.0, afterburn_provenance: 'zero_no_data',
        provenance: 'experimental', reference: 'LLNL Explosives Handbook UCRL-52997',
        test_method: 'Cylinder Expansion Test',
        solid_model: 'Mie-Grüneisen Shock Reactant', burn_model: 'Programmed Wavefront Burn', product_model: 'JWL Product Gas',
        category: 'JWL Programmed Burn Presets'
    },
    'LX-17 (TATB/Kel-F 92.5/7.5) - JWL Programmed Burn': {
        density: 1900.0, youngs_modulus: 10.5e9, poissons_ratio: 0.35, yield_stress: 52.0e6, hardening_modulus: 105.0e6, failure_strain: 0.10, tensile_failure_stress: 62.0e6,
        jc_A: 52.0e6, jc_B: 105.0e6, jc_n: 0.30, jc_C: 0.01, jc_m: 1.0, T_melt: 623.0, T_room: 293.0, Cp: 990.0, mg_gamma0: 0.64, mg_c0: 2020.0, mg_s: 2.15,
        det_vel: 7600.0, detonation_energy: 3.632e6, burn_zone_cells: 4, tau_burn_min: 1.0e-7,
        // LLNL Explosives Handbook (UCRL-52997) Table 8-7, LX-17-0, rho0 1.900, CJ P = 30.0 GPa, JWL E0 = 6.9 GPa (= detonation_energy * rho)
        jwl_A: 446e9, jwl_B: 1.339e9, jwl_R1: 3.85, jwl_R2: 1.03, jwl_omega: 0.46,
        afterburn_enabled: false, afterburn_energy: 0.0, afterburn_fuel_fraction: 0.0, afterburn_stoich_ratio: 0.0, afterburn_ignition_temp: 0.0, afterburn_tau_chem: 0.0, afterburn_c_mix: 0.0, afterburn_provenance: 'zero_no_data',
        provenance: 'experimental', reference: 'Tarver & Chidester (2005) / LLNL Explosives Handbook',
        test_method: 'Cylinder Expansion Test (1-inch & 2-inch) + Fabry-Perot',
        solid_model: 'Mie-Grüneisen Shock Reactant', burn_model: 'Programmed Wavefront Burn', product_model: 'JWL Product Gas',
        category: 'JWL Programmed Burn Presets'
    },


    // ---------------------------------------------------------
    // 10b. Crushable Foams & Cellular Absorbers (*MAT_063 / Deshpande-Fleck)
    // ---------------------------------------------------------
    'Alporas Aluminum Foam (400 kg/m³)': {
        density: 400.0, youngs_modulus: 0.45e9, poissons_ratio: 0.05, yield_stress: 1.9e6, hardening_modulus: 0.8e6, failure_strain: 0.85, tensile_failure_stress: 1.9e6,
        jc_A: 1.9e6, jc_B: 0.8e6, jc_n: 0.50, jc_C: 0.005, jc_m: 1.00, T_melt: 933.0, T_room: 293.0, Cp: 896.0, mg_gamma0: 1.00, mg_c0: 1200.0, mg_s: 1.30,
        foam_plateau_stress: 1.9e6, foam_densification_strain: 0.65, foam_alpha: 2.121, foam_hardening: 0.8e6, dp_tensile_cutoff: 1.9e6,
        provenance: 'experimental', test_method: 'Uniaxial/Hydrostatic Crush & Deshpande-Fleck Self-Similar Yield Envelope (Alporas Closed-Cell)',
        category: 'Crushable Foams & Cellular Absorbers', reference: 'Deshpande & Fleck, J. Mech. Phys. Solids 48 (2000) 1253-1283; Ashby et al. (2000)'
    },
    'Duocel Aluminum Foam (210 kg/m³)': {
        density: 210.0, youngs_modulus: 0.12e9, poissons_ratio: 0.05, yield_stress: 0.85e6, hardening_modulus: 0.35e6, failure_strain: 0.90, tensile_failure_stress: 0.85e6,
        jc_A: 0.85e6, jc_B: 0.35e6, jc_n: 0.50, jc_C: 0.005, jc_m: 1.00, T_melt: 933.0, T_room: 293.0, Cp: 896.0, mg_gamma0: 1.00, mg_c0: 900.0, mg_s: 1.25,
        foam_plateau_stress: 0.85e6, foam_densification_strain: 0.72, foam_alpha: 2.121, foam_hardening: 0.35e6, dp_tensile_cutoff: 0.85e6,
        provenance: 'experimental', test_method: 'Triaxial Crush & Deshpande-Fleck Yield Envelope (Duocel 6101-T6 Open-Cell Foam)',
        category: 'Crushable Foams & Cellular Absorbers', reference: 'Deshpande & Fleck, J. Mech. Phys. Solids 48 (2000) 1253-1283'
    },
    'Rigid Polyurethane Foam (FR-3708)': {
        density: 128.0, youngs_modulus: 48.0e6, poissons_ratio: 0.05, yield_stress: 1.15e6, hardening_modulus: 0.45e6, failure_strain: 0.85, tensile_failure_stress: 0.90e6,
        jc_A: 1.15e6, jc_B: 0.45e6, jc_n: 0.50, jc_C: 0.010, jc_m: 1.00, T_melt: 450.0, T_room: 293.0, Cp: 1400.0, mg_gamma0: 0.70, mg_c0: 650.0, mg_s: 1.20,
        foam_plateau_stress: 1.15e6, foam_densification_strain: 0.68, foam_alpha: 1.80, foam_hardening: 0.45e6, dp_tensile_cutoff: 0.90e6,
        provenance: 'experimental', test_method: 'ASTM D1621 Rigid Cellular Plastic Compression & Sandia MAT_063 Crush Calibration (8 pcf)',
        category: 'Crushable Foams & Cellular Absorbers', reference: 'General Plastics LAST-A-FOAM FR-3708 / Sandia National Laboratories MAT_063 Benchmark'
    },
    'Nomex Honeycomb Core (48 kg/m³)': {
        density: 48.0, youngs_modulus: 138.0e6, poissons_ratio: 0.01, yield_stress: 1.45e6, hardening_modulus: 0.25e6, failure_strain: 0.90, tensile_failure_stress: 0.95e6,
        jc_A: 1.45e6, jc_B: 0.25e6, jc_n: 0.50, jc_C: 0.005, jc_m: 1.00, T_melt: 670.0, T_room: 293.0, Cp: 1200.0, mg_gamma0: 0.70, mg_c0: 1700.0, mg_s: 1.20,
        foam_plateau_stress: 1.45e6, foam_densification_strain: 0.78, foam_alpha: 1.50, foam_hardening: 0.25e6, dp_tensile_cutoff: 0.95e6,
        provenance: 'experimental', test_method: 'ASTM C365 Stabilized Flatwise Honeycomb Core Crush Calibration (HRH-10-1/8-3.0)',
        category: 'Crushable Foams & Cellular Absorbers', reference: 'Hexcel HexWeb HRH-10-1/8-3.0 Aramid Honeycomb Specification'
    },

    // ---------------------------------------------------------
    // 11. Concrete Damage Models (RHT, K&C, CSCM)
    // ---------------------------------------------------------
    'Normal-Strength Concrete C35/45 (RHT Default)': {
        density: 2400.0, youngs_modulus: 34.0e9, poissons_ratio: 0.18, yield_stress: 35.0e6, hardening_modulus: 0.0, failure_strain: 0.0035, erosion_strain: 0.10, tensile_failure_stress: 3.2e6,
        jc_A: 35.0e6, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 1800.0, T_room: 293.0, Cp: 880.0, mg_gamma0: 0.85, mg_c0: 2500.0, mg_s: 1.25,
        fc: 35.0e6, ft: 3.2e6, G_f: 150.0, moisture_content: 0.0, dif_cap_compression: 2.5, dif_cap_tension: 8.0,
        rht_A: 1.60, rht_N: 0.61, rht_B: 0.70, rht_M: 0.80, rht_Q0: 0.680, rht_BQ: 0.0105, rht_D1: 0.04, rht_D2: 1.0,
        rht_p_crush: 17.0e6, rht_p_lock: 600.0e6, rht_alpha0: 1.22, rht_n_comp: 3.0, rht_betac: 0.032, rht_deltat: 0.036, rht_f_el_c: 0.53,
        provenance: 'experimental', test_method: 'Planar Plate Impact P-Alpha Compaction, Triaxial Meridian & SHPB Spall (RHT 35 MPa Reference)',
        category: 'Concrete & Geomaterial Formulations', reference: 'Riedel, Thoma, Hiermaier & Schmolinske, Int. J. Impact Eng. 23 (1999) 771-782'
    },
    'Standard Structural Concrete C30/37 (RHT)': {
        density: 2380.0, youngs_modulus: 32.0e9, poissons_ratio: 0.18, yield_stress: 30.0e6, hardening_modulus: 0.0, failure_strain: 0.0035, erosion_strain: 0.10, tensile_failure_stress: 2.8e6,
        jc_A: 30.0e6, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 1800.0, T_room: 293.0, Cp: 880.0, mg_gamma0: 0.85, mg_c0: 2450.0, mg_s: 1.25,
        fc: 30.0e6, ft: 2.8e6, G_f: 140.0, moisture_content: 0.0, dif_cap_compression: 2.5, dif_cap_tension: 8.0,
        rht_A: 1.60, rht_N: 0.61, rht_B: 0.70, rht_M: 0.80, rht_Q0: 0.680, rht_BQ: 0.0105, rht_D1: 0.04, rht_D2: 1.0,
        rht_p_crush: 15.0e6, rht_p_lock: 550.0e6, rht_alpha0: 1.25, rht_n_comp: 3.0, rht_betac: 0.032, rht_deltat: 0.036, rht_f_el_c: 0.53,
        provenance: 'hybrid', test_method: 'RHT 30 MPa Strength-Scaled Triaxial Failure Surface & P-Alpha Porous Compaction',
        category: 'Concrete & Geomaterial Formulations', reference: 'Riedel (2004) Beton unter dynamischen Lasten, EMI Report E-18/04'
    },
    'High-Strength Concrete C60/75 (RHT)': {
        density: 2450.0, youngs_modulus: 39.0e9, poissons_ratio: 0.19, yield_stress: 60.0e6, hardening_modulus: 0.0, failure_strain: 0.0030, erosion_strain: 0.10, tensile_failure_stress: 4.4e6,
        jc_A: 60.0e6, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 1800.0, T_room: 293.0, Cp: 900.0, mg_gamma0: 0.90, mg_c0: 2600.0, mg_s: 1.28,
        fc: 60.0e6, ft: 4.4e6, G_f: 180.0, moisture_content: 0.0, dif_cap_compression: 2.5, dif_cap_tension: 8.0,
        rht_A: 1.55, rht_N: 0.63, rht_B: 0.72, rht_M: 0.78, rht_Q0: 0.700, rht_BQ: 0.0100, rht_D1: 0.035, rht_D2: 1.0,
        rht_p_crush: 30.0e6, rht_p_lock: 800.0e6, rht_alpha0: 1.18, rht_n_comp: 3.0, rht_betac: 0.030, rht_deltat: 0.034, rht_f_el_c: 0.55,
        provenance: 'experimental', test_method: 'High-Strength Concrete Triaxial Compression & Projectile Penetration RHT Calibration',
        category: 'Concrete & Geomaterial Formulations', reference: 'Riedel, Kawai, Kondo (2009) Int. J. Impact Eng. 36:283-290'
    },
    'High-Performance Concrete C80/95 (RHT)': {
        density: 2500.0, youngs_modulus: 44.0e9, poissons_ratio: 0.20, yield_stress: 80.0e6, hardening_modulus: 0.0, failure_strain: 0.0028, erosion_strain: 0.12, tensile_failure_stress: 5.2e6,
        jc_A: 80.0e6, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 1800.0, T_room: 293.0, Cp: 920.0, mg_gamma0: 0.95, mg_c0: 2700.0, mg_s: 1.30,
        fc: 80.0e6, ft: 5.2e6, G_f: 210.0, moisture_content: 0.0, dif_cap_compression: 2.5, dif_cap_tension: 8.0,
        rht_A: 1.50, rht_N: 0.65, rht_B: 0.75, rht_M: 0.75, rht_Q0: 0.720, rht_BQ: 0.0095, rht_D1: 0.030, rht_D2: 1.0,
        rht_p_crush: 40.0e6, rht_p_lock: 1000.0e6, rht_alpha0: 1.15, rht_n_comp: 3.0, rht_betac: 0.028, rht_deltat: 0.032, rht_f_el_c: 0.58,
        provenance: 'hybrid', test_method: '80 MPa HPC Triaxial Compression & RHT Damage Parameter Calibration (Tu & Lu 2010)',
        category: 'Concrete & Geomaterial Formulations', reference: 'Tu & Lu, Int. J. Impact Eng. 37 (2010) 1072-1086'
    },
    'Ultra-High Performance Concrete UHPC 140 (RHT)': {
        density: 2550.0, youngs_modulus: 52.0e9, poissons_ratio: 0.21, yield_stress: 140.0e6, hardening_modulus: 0.0, failure_strain: 0.0040, erosion_strain: 0.15, tensile_failure_stress: 9.5e6,
        jc_A: 140.0e6, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 1800.0, T_room: 293.0, Cp: 950.0, mg_gamma0: 1.00, mg_c0: 2850.0, mg_s: 1.32,
        fc: 140.0e6, ft: 9.5e6, G_f: 350.0, moisture_content: 0.0, dif_cap_compression: 2.5, dif_cap_tension: 8.0,
        rht_A: 1.45, rht_N: 0.68, rht_B: 0.80, rht_M: 0.72, rht_Q0: 0.750, rht_BQ: 0.0090, rht_D1: 0.020, rht_D2: 1.0,
        rht_p_crush: 70.0e6, rht_p_lock: 1500.0e6, rht_alpha0: 1.10, rht_n_comp: 3.0, rht_betac: 0.025, rht_deltat: 0.028, rht_f_el_c: 0.60,
        provenance: 'experimental', test_method: '140 MPa UHPC Triaxial Cell, Flyer-Plate Impact & Penetration RHT Calibration',
        category: 'Concrete & Geomaterial Formulations', reference: 'Grunwald et al., Int. J. Impact Eng. 101 (2017) 1-15'
    },
    'Low-Strength Blast Berm Concrete C20/25 (RHT)': {
        density: 2300.0, youngs_modulus: 28.0e9, poissons_ratio: 0.17, yield_stress: 20.0e6, hardening_modulus: 0.0, failure_strain: 0.0040, erosion_strain: 0.08, tensile_failure_stress: 2.0e6,
        jc_A: 20.0e6, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 1800.0, T_room: 293.0, Cp: 850.0, mg_gamma0: 0.80, mg_c0: 2350.0, mg_s: 1.22,
        fc: 20.0e6, ft: 2.0e6, G_f: 120.0, moisture_content: 0.0, dif_cap_compression: 2.5, dif_cap_tension: 8.0,
        rht_A: 1.65, rht_N: 0.60, rht_B: 0.68, rht_M: 0.82, rht_Q0: 0.660, rht_BQ: 0.0110, rht_D1: 0.05, rht_D2: 1.0,
        rht_p_crush: 10.0e6, rht_p_lock: 450.0e6, rht_alpha0: 1.30, rht_n_comp: 3.0, rht_betac: 0.035, rht_deltat: 0.040, rht_f_el_c: 0.50,
        provenance: 'hybrid', test_method: '20 MPa Sacrificial Concrete RHT Strength-Scaled P-Alpha & Triaxial Meridian Fit',
        category: 'Concrete & Geomaterial Formulations', reference: 'Riedel et al. (1999) RHT Scaling to 20 MPa Concrete'
    },

    // K&C Concrete Models
    'Normal-Strength Concrete C35/45 (K&C Auto MAT_072R3)': {
        density: 2400.0, youngs_modulus: 34.0e9, poissons_ratio: 0.18, yield_stress: 35.0e6, hardening_modulus: 0.0, failure_strain: 0.0035, erosion_strain: 0.10, tensile_failure_stress: 3.2e6,
        jc_A: 35.0e6, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 1800.0, T_room: 293.0, Cp: 880.0, mg_gamma0: 0.85, mg_c0: 2500.0, mg_s: 1.25,
        fc: 35.0e6, ft: 3.2e6, G_f: 150.0, moisture_content: 0.0, dif_cap_compression: 2.5, dif_cap_tension: 8.0,
        kc_auto_generate: true, kc_a0: 11.67e6, kc_a1: 0.45, kc_a2: 4.286e-9, kc_a0y: 5.25e6, kc_a1y: 0.45, kc_a2y: 4.286e-9, kc_a1r: 0.75, kc_a2r: 5.714e-9, kc_b1: 1.60, kc_omega: 0.50,
        provenance: 'experimental', test_method: 'WSMR 45.4 MPa / 35 MPa Triaxial Compression Three-Surface K&C MAT_072R3 Calibration',
        category: 'Concrete & Geomaterial Formulations', reference: 'Malvar, Crawford, Guha & Morrill, Int. J. Impact Eng. 19 (1997) 847-873'
    },
    'Standard Structural Concrete C30/37 (K&C Auto)': {
        density: 2380.0, youngs_modulus: 32.0e9, poissons_ratio: 0.18, yield_stress: 30.0e6, hardening_modulus: 0.0, failure_strain: 0.0035, erosion_strain: 0.10, tensile_failure_stress: 2.8e6,
        jc_A: 30.0e6, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 1800.0, T_room: 293.0, Cp: 880.0, mg_gamma0: 0.85, mg_c0: 2450.0, mg_s: 1.25,
        fc: 30.0e6, ft: 2.8e6, G_f: 140.0, moisture_content: 0.0, dif_cap_compression: 2.5, dif_cap_tension: 8.0,
        kc_auto_generate: true, kc_a0: 10.0e6, kc_a1: 0.45, kc_a2: 5.00e-9, kc_a0y: 4.50e6, kc_a1y: 0.45, kc_a2y: 5.00e-9, kc_a1r: 0.75, kc_a2r: 6.67e-9, kc_b1: 1.60, kc_omega: 0.50,
        provenance: 'hybrid', test_method: 'Malvar et al. (1997) K&C Release III Unconfined Compressive Strength Scaling (fc = 30 MPa)',
        category: 'Concrete & Geomaterial Formulations', reference: 'Malvar et al. (1997) Karagozian & Case TR-97-53.1 (MAT_072R3 Auto-Generation)'
    },
    'High-Strength Concrete C60/75 (K&C Auto)': {
        density: 2450.0, youngs_modulus: 39.0e9, poissons_ratio: 0.19, yield_stress: 60.0e6, hardening_modulus: 0.0, failure_strain: 0.0030, erosion_strain: 0.10, tensile_failure_stress: 4.4e6,
        jc_A: 60.0e6, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 1800.0, T_room: 293.0, Cp: 900.0, mg_gamma0: 0.90, mg_c0: 2600.0, mg_s: 1.28,
        fc: 60.0e6, ft: 4.4e6, G_f: 180.0, moisture_content: 0.0, dif_cap_compression: 2.5, dif_cap_tension: 8.0,
        kc_auto_generate: true, kc_a0: 20.0e6, kc_a1: 0.45, kc_a2: 2.50e-9, kc_a0y: 9.00e6, kc_a1y: 0.45, kc_a2y: 2.50e-9, kc_a1r: 0.75, kc_a2r: 3.33e-9, kc_b1: 1.60, kc_omega: 0.50,
        provenance: 'hybrid', test_method: 'Malvar et al. (1997) K&C Release III Unconfined Compressive Strength Scaling (fc = 60 MPa)',
        category: 'Concrete & Geomaterial Formulations', reference: 'Malvar et al. (1997) Karagozian & Case TR-97-53.1 (MAT_072R3 Auto-Generation)'
    },
    'High-Performance Concrete C80/95 (K&C Auto)': {
        density: 2500.0, youngs_modulus: 44.0e9, poissons_ratio: 0.20, yield_stress: 80.0e6, hardening_modulus: 0.0, failure_strain: 0.0028, erosion_strain: 0.12, tensile_failure_stress: 5.2e6,
        jc_A: 80.0e6, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 1800.0, T_room: 293.0, Cp: 920.0, mg_gamma0: 0.95, mg_c0: 2700.0, mg_s: 1.30,
        fc: 80.0e6, ft: 5.2e6, G_f: 210.0, moisture_content: 0.0, dif_cap_compression: 2.5, dif_cap_tension: 8.0,
        kc_auto_generate: true, kc_a0: 26.67e6, kc_a1: 0.45, kc_a2: 1.875e-9, kc_a0y: 12.0e6, kc_a1y: 0.45, kc_a2y: 1.875e-9, kc_a1r: 0.75, kc_a2r: 2.50e-9, kc_b1: 1.60, kc_omega: 0.50,
        provenance: 'hybrid', test_method: 'Malvar et al. (1997) K&C Release III Unconfined Compressive Strength Scaling (fc = 80 MPa)',
        category: 'Concrete & Geomaterial Formulations', reference: 'Malvar et al. (1997) Karagozian & Case TR-97-53.1 (MAT_072R3 Auto-Generation)'
    },
    'Ultra-High Performance Concrete UHPC 140 (K&C Auto)': {
        density: 2550.0, youngs_modulus: 52.0e9, poissons_ratio: 0.21, yield_stress: 140.0e6, hardening_modulus: 0.0, failure_strain: 0.0040, erosion_strain: 0.15, tensile_failure_stress: 9.5e6,
        jc_A: 140.0e6, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 1800.0, T_room: 293.0, Cp: 950.0, mg_gamma0: 1.00, mg_c0: 2850.0, mg_s: 1.32,
        fc: 140.0e6, ft: 9.5e6, G_f: 350.0, moisture_content: 0.0, dif_cap_compression: 2.5, dif_cap_tension: 8.0,
        kc_auto_generate: true, kc_a0: 46.67e6, kc_a1: 0.45, kc_a2: 1.07e-9, kc_a0y: 21.0e6, kc_a1y: 0.45, kc_a2y: 1.07e-9, kc_a1r: 0.75, kc_a2r: 1.43e-9, kc_b1: 1.60, kc_omega: 0.50,
        provenance: 'hybrid', test_method: 'Malvar et al. (1997) / Crawford et al. (2012) K&C Release III UHPC Scaling (fc = 140 MPa)',
        category: 'Concrete & Geomaterial Formulations', reference: 'Malvar et al. (1997); Crawford et al. (2012) K&C MAT_072R3 UHPC Calibration'
    },

    // CSCM Concrete Models
    'Normal-Strength Concrete C35/45 (CSCM MAT_159 Standard)': {
        density: 2400.0, youngs_modulus: 34.0e9, poissons_ratio: 0.18, yield_stress: 35.0e6, hardening_modulus: 0.0, failure_strain: 0.0035, erosion_strain: 0.10, tensile_failure_stress: 3.2e6,
        jc_A: 35.0e6, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 1800.0, T_room: 293.0, Cp: 880.0, mg_gamma0: 0.85, mg_c0: 2500.0, mg_s: 1.25,
        fc: 35.0e6, ft: 3.2e6, G_f: 150.0, moisture_content: 0.0, dif_cap_compression: 2.5, dif_cap_tension: 8.0,
        cscm_alpha: 14.0e6, cscm_theta: 0.15, cscm_lambda: 10.5e6, cscm_beta: 2.85e-9, cscm_R: 5.0, cscm_X0: 87.5e6, cscm_W: 0.05, cscm_D1: 2.5e-9, cscm_D2: 3.0e-17,
        provenance: 'experimental', test_method: 'FHWA-HRT-05-062 Triaxial Compression, Isotropic Cap & Fracture Energy Calibration (35 MPa)',
        category: 'Concrete & Geomaterial Formulations', reference: 'Murray, Y. D. (2007) FHWA-HRT-05-062 Users Manual for LS-DYNA Concrete Model MAT_159'
    },
    'Standard Structural Concrete C30/37 (CSCM)': {
        density: 2380.0, youngs_modulus: 32.0e9, poissons_ratio: 0.18, yield_stress: 30.0e6, hardening_modulus: 0.0, failure_strain: 0.0035, erosion_strain: 0.10, tensile_failure_stress: 2.8e6,
        jc_A: 30.0e6, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 1800.0, T_room: 293.0, Cp: 880.0, mg_gamma0: 0.85, mg_c0: 2450.0, mg_s: 1.25,
        fc: 30.0e6, ft: 2.8e6, G_f: 140.0, moisture_content: 0.0, dif_cap_compression: 2.5, dif_cap_tension: 8.0,
        cscm_alpha: 12.0e6, cscm_theta: 0.15, cscm_lambda: 9.0e6, cscm_beta: 2.85e-9, cscm_R: 5.0, cscm_X0: 75.0e6, cscm_W: 0.05, cscm_D1: 2.5e-9, cscm_D2: 3.0e-17,
        provenance: 'experimental', test_method: 'FHWA-HRT-05-062 Continuous Surface Cap Model (CSCM) 30 MPa Baseline Calibration',
        category: 'Concrete & Geomaterial Formulations', reference: 'Murray, Y. D. (2007) FHWA-HRT-05-062 CSCM Concrete Calibration'
    },
    'High-Strength Concrete C60/75 (CSCM)': {
        density: 2450.0, youngs_modulus: 39.0e9, poissons_ratio: 0.19, yield_stress: 60.0e6, hardening_modulus: 0.0, failure_strain: 0.0030, erosion_strain: 0.10, tensile_failure_stress: 4.4e6,
        jc_A: 60.0e6, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 1800.0, T_room: 293.0, Cp: 900.0, mg_gamma0: 0.90, mg_c0: 2600.0, mg_s: 1.28,
        fc: 60.0e6, ft: 4.4e6, G_f: 180.0, moisture_content: 0.0, dif_cap_compression: 2.5, dif_cap_tension: 8.0,
        cscm_alpha: 24.0e6, cscm_theta: 0.14, cscm_lambda: 18.0e6, cscm_beta: 2.70e-9, cscm_R: 5.0, cscm_X0: 150.0e6, cscm_W: 0.045, cscm_D1: 2.2e-9, cscm_D2: 3.0e-17,
        provenance: 'hybrid', test_method: 'Murray (2007) FHWA-HRT-05-062 CSCM Strength-Parameterized Calibration (fc = 60 MPa)',
        category: 'Concrete & Geomaterial Formulations', reference: 'Murray, Y. D. (2007) FHWA-HRT-05-062 CSCM High-Strength Concrete'
    },
    'High-Performance Concrete C80/95 (CSCM)': {
        density: 2500.0, youngs_modulus: 44.0e9, poissons_ratio: 0.20, yield_stress: 80.0e6, hardening_modulus: 0.0, failure_strain: 0.0028, erosion_strain: 0.12, tensile_failure_stress: 5.2e6,
        jc_A: 80.0e6, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 1800.0, T_room: 293.0, Cp: 920.0, mg_gamma0: 0.95, mg_c0: 2700.0, mg_s: 1.30,
        fc: 80.0e6, ft: 5.2e6, G_f: 210.0, moisture_content: 0.0, dif_cap_compression: 2.5, dif_cap_tension: 8.0,
        cscm_alpha: 32.0e6, cscm_theta: 0.13, cscm_lambda: 24.0e6, cscm_beta: 2.60e-9, cscm_R: 5.0, cscm_X0: 200.0e6, cscm_W: 0.040, cscm_D1: 2.0e-9, cscm_D2: 3.0e-17,
        provenance: 'hybrid', test_method: 'Murray (2007) FHWA-HRT-05-062 CSCM Strength-Parameterized Calibration (fc = 80 MPa)',
        category: 'Concrete & Geomaterial Formulations', reference: 'Murray, Y. D. (2007) FHWA-HRT-05-062 CSCM High Performance Concrete'
    },
    'Ultra-High Performance Concrete UHPC 140 (CSCM)': {
        density: 2550.0, youngs_modulus: 52.0e9, poissons_ratio: 0.21, yield_stress: 140.0e6, hardening_modulus: 0.0, failure_strain: 0.0040, erosion_strain: 0.15, tensile_failure_stress: 9.5e6,
        jc_A: 140.0e6, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 1800.0, T_room: 293.0, Cp: 950.0, mg_gamma0: 1.00, mg_c0: 2850.0, mg_s: 1.32,
        fc: 140.0e6, ft: 9.5e6, G_f: 350.0, moisture_content: 0.0, dif_cap_compression: 2.5, dif_cap_tension: 8.0,
        cscm_alpha: 56.0e6, cscm_theta: 0.12, cscm_lambda: 42.0e6, cscm_beta: 2.50e-9, cscm_R: 5.0, cscm_X0: 350.0e6, cscm_W: 0.035, cscm_D1: 1.8e-9, cscm_D2: 3.0e-17,
        provenance: 'hybrid', test_method: 'CSCM MAT_159 High-Confinement Shear & Cap Surface Scaling to 140 MPa UHPC',
        category: 'Concrete & Geomaterial Formulations', reference: 'Murray (2007) FHWA-HRT-05-062 / UHPC CSCM Calibration'
    },

    // ---------------------------------------------------------
    // 12. Ideal Gas Presets (Eulerian CFD)
    // ---------------------------------------------------------
    'Air (Standard STP, gamma=1.4)': {
        density: 1.225, youngs_modulus: 1.42e5, poissons_ratio: 0.0, yield_stress: 0.0, hardening_modulus: 0.0, failure_strain: 100.0, tensile_failure_stress: 0.0,
        jc_A: 0.0, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 10000.0, T_room: 288.15, Cp: 1005.0, mg_gamma0: 0.40, mg_c0: 340.0, mg_s: 1.00,
        atm_pressure: 101325.0, atm_temperature: 288.15, gamma: 1.40, ideal_gamma: 1.40, ideal_R: 287.058,
        provenance: 'experimental', test_method: 'ISO 2533 / ICAO International Standard Atmosphere Sea-Level Calorimetric & Acoustic Reference (15°C)',
        category: 'Ideal Gas Presets', reference: 'Standard Atmosphere (ISO 2533 / NASA-TM-X-74335)'
    },
    'Air (Dry Sea-Level STP)': {
        density: 1.204, youngs_modulus: 1.42e5, poissons_ratio: 0.0, yield_stress: 0.0, hardening_modulus: 0.0, failure_strain: 100.0, tensile_failure_stress: 0.0,
        jc_A: 0.0, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 10000.0, T_room: 293.15, Cp: 1006.0, mg_gamma0: 0.40, mg_c0: 343.2, mg_s: 1.00,
        atm_pressure: 101325.0, atm_temperature: 293.15, gamma: 1.40, ideal_gamma: 1.40, ideal_R: 287.058,
        provenance: 'experimental', test_method: 'NIST / ISO Dry Air Equation of State at 293.15 K (20°C) and 101.325 kPa',
        category: 'Ideal Gas Presets', reference: 'ISO Standard Atmosphere Sea-Level 20°C / NIST Lemmon et al. (2000)'
    },
    'Air (Stratosphere 20km)': {
        density: 0.0889, youngs_modulus: 7.74e3, poissons_ratio: 0.0, yield_stress: 0.0, hardening_modulus: 0.0, failure_strain: 100.0, tensile_failure_stress: 0.0,
        jc_A: 0.0, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 10000.0, T_room: 216.65, Cp: 1005.0, mg_gamma0: 0.40, mg_c0: 295.0, mg_s: 1.00,
        atm_pressure: 5529.0, atm_temperature: 216.65, gamma: 1.40, ideal_gamma: 1.40, ideal_R: 287.058,
        provenance: 'experimental', test_method: 'US Standard Atmosphere 1976 Lower-Stratosphere Geopotential Altitude Sounding (20 km)',
        category: 'Ideal Gas Presets', reference: 'US Standard Atmosphere 1976 (NOAA-S/T 76-1562, 20 km altitude)'
    },
    'Air (High-Temperature Shock 1000K)': {
        density: 0.353, youngs_modulus: 1.37e5, poissons_ratio: 0.0, yield_stress: 0.0, hardening_modulus: 0.0, failure_strain: 100.0, tensile_failure_stress: 0.0,
        jc_A: 0.0, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 10000.0, T_room: 293.0, Cp: 1142.0, mg_gamma0: 0.35, mg_c0: 624.0, mg_s: 1.00,
        atm_pressure: 101325.0, atm_temperature: 1000.0, gamma: 1.35, ideal_gamma: 1.35, ideal_R: 287.058,
        provenance: 'experimental', test_method: 'NIST JANAF Vibrationally Excited High-Temperature Dry Air Calorimetry (1000 K, 1 atm)',
        category: 'Ideal Gas Presets', reference: 'NIST-JANAF Thermochemical Tables (Chase 1998, Air @ 1000 K)'
    },
    'Nitrogen (N2, gamma=1.40)': {
        density: 1.165, youngs_modulus: 1.42e5, poissons_ratio: 0.0, yield_stress: 0.0, hardening_modulus: 0.0, failure_strain: 100.0, tensile_failure_stress: 0.0,
        jc_A: 0.0, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 10000.0, T_room: 293.15, Cp: 1040.0, mg_gamma0: 0.40, mg_c0: 349.0, mg_s: 1.00,
        atm_pressure: 101325.0, atm_temperature: 293.15, gamma: 1.40, ideal_gamma: 1.40, ideal_R: 296.80,
        provenance: 'experimental', test_method: 'NIST Reference Fluid Thermodynamic & Transport Properties (REFPROP) @ 293.15 K, 101.325 kPa',
        category: 'Ideal Gas Presets', reference: 'Span, Lemmon, Jacobsen, Wagner & Yokozeki, J. Phys. Chem. Ref. Data 29 (2000) / NIST WebBook'
    },
    'Oxygen (O2, gamma=1.40)': {
        density: 1.330, youngs_modulus: 1.42e5, poissons_ratio: 0.0, yield_stress: 0.0, hardening_modulus: 0.0, failure_strain: 100.0, tensile_failure_stress: 0.0,
        jc_A: 0.0, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 10000.0, T_room: 293.15, Cp: 918.0, mg_gamma0: 0.40, mg_c0: 326.0, mg_s: 1.00,
        atm_pressure: 101325.0, atm_temperature: 293.15, gamma: 1.40, ideal_gamma: 1.40, ideal_R: 259.84,
        provenance: 'experimental', test_method: 'NIST REFPROP Thermophysical Equation of State @ 293.15 K, 101.325 kPa',
        category: 'Ideal Gas Presets', reference: 'Schmidt & Wagner, Fluid Phase Equilib. 19 (1985) / NIST Chemistry WebBook (Oxygen Gas)'
    },
    'Helium (Noble, gamma=1.667)': {
        density: 0.1693, youngs_modulus: 1.69e5, poissons_ratio: 0.0, yield_stress: 0.0, hardening_modulus: 0.0, failure_strain: 100.0, tensile_failure_stress: 0.0,
        jc_A: 0.0, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 10000.0, T_room: 288.15, Cp: 5193.0, mg_gamma0: 0.667, mg_c0: 1007.0, mg_s: 1.00,
        atm_pressure: 101325.0, atm_temperature: 288.15, gamma: 1.667, ideal_gamma: 1.667, ideal_R: 2077.1,
        provenance: 'experimental', test_method: 'Monatomic Noble Gas Calorimetric & Acoustic Reference @ 288.15 K, 101.325 kPa',
        category: 'Ideal Gas Presets', reference: 'NIST Chemistry WebBook (Helium Thermophysical Properties)'
    },
    'Argon (Noble, gamma=1.667)': {
        density: 1.690, youngs_modulus: 1.69e5, poissons_ratio: 0.0, yield_stress: 0.0, hardening_modulus: 0.0, failure_strain: 100.0, tensile_failure_stress: 0.0,
        jc_A: 0.0, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 10000.0, T_room: 288.15, Cp: 520.0, mg_gamma0: 0.667, mg_c0: 319.0, mg_s: 1.00,
        atm_pressure: 101325.0, atm_temperature: 288.15, gamma: 1.667, ideal_gamma: 1.667, ideal_R: 208.13,
        provenance: 'experimental', test_method: 'Monatomic Noble Gas Calorimetric & Acoustic Reference @ 288.15 K, 101.325 kPa',
        category: 'Ideal Gas Presets', reference: 'Tegeler, Span & Wagner, J. Phys. Chem. Ref. Data 28 (1999) / NIST WebBook'
    },
    'Neon (Noble, gamma=1.667)': {
        density: 0.8390, youngs_modulus: 1.69e5, poissons_ratio: 0.0, yield_stress: 0.0, hardening_modulus: 0.0, failure_strain: 100.0, tensile_failure_stress: 0.0,
        jc_A: 0.0, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 10000.0, T_room: 293.15, Cp: 1030.0, mg_gamma0: 0.667, mg_c0: 449.0, mg_s: 1.00,
        atm_pressure: 101325.0, atm_temperature: 293.15, gamma: 1.667, ideal_gamma: 1.667, ideal_R: 411.95,
        provenance: 'experimental', test_method: 'Monatomic Noble Gas Calorimetric & Acoustic Reference @ 293.15 K, 101.325 kPa',
        category: 'Ideal Gas Presets', reference: 'NIST Chemistry WebBook (Neon Gas)'
    },
    'Krypton (Noble, gamma=1.667)': {
        density: 3.484, youngs_modulus: 1.69e5, poissons_ratio: 0.0, yield_stress: 0.0, hardening_modulus: 0.0, failure_strain: 100.0, tensile_failure_stress: 0.0,
        jc_A: 0.0, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 10000.0, T_room: 293.15, Cp: 248.0, mg_gamma0: 0.667, mg_c0: 221.0, mg_s: 1.00,
        atm_pressure: 101325.0, atm_temperature: 293.15, gamma: 1.667, ideal_gamma: 1.667, ideal_R: 99.22,
        provenance: 'experimental', test_method: 'Monatomic Noble Gas Calorimetric & Acoustic Reference @ 293.15 K, 101.325 kPa',
        category: 'Ideal Gas Presets', reference: 'NIST Chemistry WebBook (Krypton Gas)'
    },
    'Xenon (Noble, gamma=1.667)': {
        density: 5.458, youngs_modulus: 1.69e5, poissons_ratio: 0.0, yield_stress: 0.0, hardening_modulus: 0.0, failure_strain: 100.0, tensile_failure_stress: 0.0,
        jc_A: 0.0, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 10000.0, T_room: 293.15, Cp: 158.0, mg_gamma0: 0.667, mg_c0: 176.0, mg_s: 1.00,
        atm_pressure: 101325.0, atm_temperature: 293.15, gamma: 1.667, ideal_gamma: 1.667, ideal_R: 63.33,
        provenance: 'experimental', test_method: 'Monatomic Noble Gas Calorimetric & Acoustic Reference @ 293.15 K, 101.325 kPa',
        category: 'Ideal Gas Presets', reference: 'NIST Chemistry WebBook (Xenon Gas)'
    },
    'Hydrogen (H2, gamma=1.41)': {
        density: 0.0853, youngs_modulus: 1.43e5, poissons_ratio: 0.0, yield_stress: 0.0, hardening_modulus: 0.0, failure_strain: 100.0, tensile_failure_stress: 0.0,
        jc_A: 0.0, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 10000.0, T_room: 288.15, Cp: 14300.0, mg_gamma0: 0.41, mg_c0: 1290.0, mg_s: 1.00,
        atm_pressure: 101325.0, atm_temperature: 288.15, gamma: 1.41, ideal_gamma: 1.41, ideal_R: 4124.2,
        provenance: 'experimental', test_method: 'NIST REFPROP Normal Hydrogen Equation of State @ 288.15 K, 101.325 kPa',
        category: 'Ideal Gas Presets', reference: 'Leachman, Jacobsen, Penoncello & Lemmon, J. Phys. Chem. Ref. Data 38 (2009) / NIST WebBook'
    },
    'Methane (CH4, gamma=1.32)': {
        density: 0.6785, youngs_modulus: 1.34e5, poissons_ratio: 0.0, yield_stress: 0.0, hardening_modulus: 0.0, failure_strain: 100.0, tensile_failure_stress: 0.0,
        jc_A: 0.0, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 10000.0, T_room: 288.15, Cp: 2220.0, mg_gamma0: 0.32, mg_c0: 430.0, mg_s: 1.00,
        atm_pressure: 101325.0, atm_temperature: 288.15, gamma: 1.32, ideal_gamma: 1.32, ideal_R: 518.28,
        provenance: 'experimental', test_method: 'NIST REFPROP Methane Equation of State @ 288.15 K, 101.325 kPa',
        category: 'Ideal Gas Presets', reference: 'Setzmann & Wagner, J. Phys. Chem. Ref. Data 20 (1991) / NIST Chemistry WebBook'
    },
    'Propane (C3H8, gamma=1.13)': {
        density: 1.833, youngs_modulus: 1.14e5, poissons_ratio: 0.0, yield_stress: 0.0, hardening_modulus: 0.0, failure_strain: 100.0, tensile_failure_stress: 0.0,
        jc_A: 0.0, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 10000.0, T_room: 293.15, Cp: 1670.0, mg_gamma0: 0.13, mg_c0: 247.0, mg_s: 1.00,
        atm_pressure: 101325.0, atm_temperature: 293.15, gamma: 1.13, ideal_gamma: 1.13, ideal_R: 188.56,
        provenance: 'experimental', test_method: 'NIST REFPROP Propane Equation of State @ 293.15 K, 101.325 kPa',
        category: 'Ideal Gas Presets', reference: 'Lemmon, McLinden & Wagner, J. Chem. Eng. Data 54 (2009) / NIST Chemistry WebBook'
    },
    'Ethylene (C2H4, gamma=1.24)': {
        density: 1.166, youngs_modulus: 1.26e5, poissons_ratio: 0.0, yield_stress: 0.0, hardening_modulus: 0.0, failure_strain: 100.0, tensile_failure_stress: 0.0,
        jc_A: 0.0, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 10000.0, T_room: 293.15, Cp: 1540.0, mg_gamma0: 0.24, mg_c0: 327.0, mg_s: 1.00,
        atm_pressure: 101325.0, atm_temperature: 293.15, gamma: 1.24, ideal_gamma: 1.24, ideal_R: 296.38,
        provenance: 'experimental', test_method: 'NIST REFPROP Ethylene Equation of State @ 293.15 K, 101.325 kPa',
        category: 'Ideal Gas Presets', reference: 'Smukala, Span & Wagner, J. Phys. Chem. Ref. Data 29 (2000) / NIST Chemistry WebBook'
    },
    'Acetylene (C2H2, gamma=1.23)': {
        density: 1.082, youngs_modulus: 1.25e5, poissons_ratio: 0.0, yield_stress: 0.0, hardening_modulus: 0.0, failure_strain: 100.0, tensile_failure_stress: 0.0,
        jc_A: 0.0, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 10000.0, T_room: 293.15, Cp: 1690.0, mg_gamma0: 0.23, mg_c0: 340.0, mg_s: 1.00,
        atm_pressure: 101325.0, atm_temperature: 293.15, gamma: 1.23, ideal_gamma: 1.23, ideal_R: 319.33,
        provenance: 'experimental', test_method: 'NIST-JANAF Acetylene Calorimetric & Acoustic Reference @ 293.15 K, 101.325 kPa',
        category: 'Ideal Gas Presets', reference: 'NIST Chemistry WebBook (Acetylene Gas)'
    },
    'Carbon Monoxide (CO, gamma=1.40)': {
        density: 1.164, youngs_modulus: 1.42e5, poissons_ratio: 0.0, yield_stress: 0.0, hardening_modulus: 0.0, failure_strain: 100.0, tensile_failure_stress: 0.0,
        jc_A: 0.0, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 10000.0, T_room: 293.15, Cp: 1040.0, mg_gamma0: 0.40, mg_c0: 349.0, mg_s: 1.00,
        atm_pressure: 101325.0, atm_temperature: 293.15, gamma: 1.40, ideal_gamma: 1.40, ideal_R: 296.84,
        provenance: 'experimental', test_method: 'NIST REFPROP Carbon Monoxide Equation of State @ 293.15 K, 101.325 kPa',
        category: 'Ideal Gas Presets', reference: 'NIST Chemistry WebBook (Carbon Monoxide)'
    },
    'Carbon Dioxide (CO2, gamma=1.30)': {
        density: 1.861, youngs_modulus: 1.32e5, poissons_ratio: 0.0, yield_stress: 0.0, hardening_modulus: 0.0, failure_strain: 100.0, tensile_failure_stress: 0.0,
        jc_A: 0.0, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 10000.0, T_room: 288.15, Cp: 844.0, mg_gamma0: 0.30, mg_c0: 258.0, mg_s: 1.00,
        atm_pressure: 101325.0, atm_temperature: 288.15, gamma: 1.30, ideal_gamma: 1.30, ideal_R: 188.92,
        provenance: 'experimental', test_method: 'Span-Wagner CO2 Reference Equation of State @ 288.15 K, 101.325 kPa',
        category: 'Ideal Gas Presets', reference: 'Span & Wagner, J. Phys. Chem. Ref. Data 25 (1996) / NIST Chemistry WebBook'
    },
    'Sulfur Hexafluoride (SF6, gamma=1.09)': {
        density: 6.072, youngs_modulus: 1.10e5, poissons_ratio: 0.0, yield_stress: 0.0, hardening_modulus: 0.0, failure_strain: 100.0, tensile_failure_stress: 0.0,
        jc_A: 0.0, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 10000.0, T_room: 293.15, Cp: 665.0, mg_gamma0: 0.09, mg_c0: 152.0, mg_s: 1.00,
        atm_pressure: 101325.0, atm_temperature: 293.15, gamma: 1.09, ideal_gamma: 1.09, ideal_R: 56.927,
        provenance: 'experimental', test_method: 'Guder-Wagner SF6 Reference Equation of State @ 293.15 K, 101.325 kPa',
        category: 'Ideal Gas Presets', reference: 'Guder & Wagner, J. Phys. Chem. Ref. Data 38 (2009) / NIST Chemistry WebBook'
    },
    'Ammonia (NH3, gamma=1.31)': {
        density: 0.7080, youngs_modulus: 1.33e5, poissons_ratio: 0.0, yield_stress: 0.0, hardening_modulus: 0.0, failure_strain: 100.0, tensile_failure_stress: 0.0,
        jc_A: 0.0, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 10000.0, T_room: 293.15, Cp: 2170.0, mg_gamma0: 0.31, mg_c0: 430.0, mg_s: 1.00,
        atm_pressure: 101325.0, atm_temperature: 293.15, gamma: 1.31, ideal_gamma: 1.31, ideal_R: 488.21,
        provenance: 'experimental', test_method: 'NIST REFPROP Ammonia Equation of State @ 293.15 K, 101.325 kPa',
        category: 'Ideal Gas Presets', reference: 'Tillner-Roth et al. (1993) / NIST Chemistry WebBook (Ammonia Gas)'
    },
    'Nitrous Oxide (N2O, gamma=1.30)': {
        density: 1.830, youngs_modulus: 1.32e5, poissons_ratio: 0.0, yield_stress: 0.0, hardening_modulus: 0.0, failure_strain: 100.0, tensile_failure_stress: 0.0,
        jc_A: 0.0, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 10000.0, T_room: 293.15, Cp: 880.0, mg_gamma0: 0.30, mg_c0: 263.0, mg_s: 1.00,
        atm_pressure: 101325.0, atm_temperature: 293.15, gamma: 1.30, ideal_gamma: 1.30, ideal_R: 188.91,
        provenance: 'experimental', test_method: 'NIST REFPROP Nitrous Oxide Equation of State @ 293.15 K, 101.325 kPa',
        category: 'Ideal Gas Presets', reference: 'NIST Chemistry WebBook (Nitrous Oxide)'
    },
    'Water Vapor / Steam (H2O, gamma=1.33)': {
        density: 0.5884, youngs_modulus: 1.35e5, poissons_ratio: 0.0, yield_stress: 0.0, hardening_modulus: 0.0, failure_strain: 100.0, tensile_failure_stress: 0.0,
        jc_A: 0.0, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 10000.0, T_room: 373.15, Cp: 2080.0, mg_gamma0: 0.33, mg_c0: 478.0, mg_s: 1.00,
        atm_pressure: 101325.0, atm_temperature: 373.15, gamma: 1.33, ideal_gamma: 1.33, ideal_R: 461.52,
        provenance: 'experimental', test_method: 'IAPWS-IF97 Saturated Dry Steam Equation of State @ 373.15 K (100°C), 101.325 kPa',
        category: 'Ideal Gas Presets', reference: 'Wagner & Pruss, J. Phys. Chem. Ref. Data 31 (2002) / IAPWS-IF97 Steam Tables'
    },
    'Chlorine (Cl2, gamma=1.34)': {
        density: 2.948, youngs_modulus: 1.36e5, poissons_ratio: 0.0, yield_stress: 0.0, hardening_modulus: 0.0, failure_strain: 100.0, tensile_failure_stress: 0.0,
        jc_A: 0.0, jc_B: 0.0, jc_n: 1.00, jc_C: 0.0, jc_m: 1.00, T_melt: 10000.0, T_room: 293.15, Cp: 480.0, mg_gamma0: 0.34, mg_c0: 215.0, mg_s: 1.00,
        atm_pressure: 101325.0, atm_temperature: 293.15, gamma: 1.34, ideal_gamma: 1.34, ideal_R: 117.26,
        provenance: 'experimental', test_method: 'NIST-JANAF Chlorine Gas Calorimetric & Acoustic Reference @ 293.15 K, 101.325 kPa',
        category: 'Ideal Gas Presets', reference: 'NIST Chemistry WebBook (Chlorine Gas)'
    },

    // ---------------------------------------------------------
    // 13. JWL Detonation Gas Presets (Eulerian CFD)
    // ---------------------------------------------------------
    'TNT (Trinitrotoluene)': {
        density: 1630.0, youngs_modulus: 6.0e9, poissons_ratio: 0.35, yield_stress: 20.0e6, hardening_modulus: 120.0e6, failure_strain: 0.07, tensile_failure_stress: 5.0e6,
        jc_A: 20.0e6, jc_B: 60.0e6, jc_n: 0.38, jc_C: 0.010, jc_m: 1.00, T_melt: 354.0, T_room: 293.0, Cp: 1260.0, mg_gamma0: 0.92, mg_c0: 2470.0, mg_s: 1.59,
        composition: 'TNT', rho: 1630.0, detonation_energy: 4.294e6, det_vel: 6930.0, jwl_A: 371.2e9, jwl_B: 3.231e9, jwl_R1: 4.15, jwl_R2: 0.95, jwl_omega: 0.30,
        ideal_gamma: 1.40, ideal_rho_0: 1630.0, ideal_e_0: 4.294e6,
        // Real Empirical Afterburn Calorimetry (Cooper 1996, LLNL UCRL-52997, Kuhl et al. 2010; OB = -74%)
        afterburn_enabled: true, afterburn_energy: 1.071e7, afterburn_fuel_fraction: 0.35, afterburn_stoich_ratio: 2.67, afterburn_ignition_temp: 600.0, afterburn_tau_chem: 1.0e-5, afterburn_c_mix: 50.0, afterburn_provenance: 'real_calibrated',
        provenance: 'experimental', test_method: 'Cylinder Expansion Test (1-inch & 2-inch) + Detonation Calorimetry (Ornellas 1982)',
        category: 'JWL Detonation Gas Presets', reference: 'Dobratz, B. M. LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    'Ammonium Picrate (Explosive D)': {
        density: 1420.0, youngs_modulus: 6.0e9, poissons_ratio: 0.35, yield_stress: 20.0e6, hardening_modulus: 100.0e6, failure_strain: 0.07, tensile_failure_stress: 5.0e6,
        jc_A: 20.0e6, jc_B: 60.0e6, jc_n: 0.38, jc_C: 0.010, jc_m: 1.00, T_melt: 540.0, T_room: 293.0, Cp: 1200.0, mg_gamma0: 0.92, mg_c0: 2400.0, mg_s: 1.59,
        // LLNL Explosives Handbook (UCRL-52997) Table 8-7, 'Explosive D', rho0 1.42, CJ P = 16.0 GPa, JWL E0 = 5.4 GPa (= detonation_energy * rho).
        // The handbook marks this fit as having no cylinder-test data, i.e. an estimate. It is valid at 1.42 g/cc only.
        composition: 'Ammonium Picrate', rho: 1420.0, detonation_energy: 3.803e6, det_vel: 6500.0, jwl_A: 300.7e9, jwl_B: 3.94e9, jwl_R1: 4.30, jwl_R2: 1.20, jwl_omega: 0.35,
        ideal_gamma: 1.40, ideal_rho_0: 1420.0, ideal_e_0: 3.803e6,
        afterburn_enabled: false, afterburn_energy: 0.0, afterburn_fuel_fraction: 0.0, afterburn_stoich_ratio: 0.0, afterburn_ignition_temp: 0.0, afterburn_tau_chem: 0.0, afterburn_c_mix: 0.0, afterburn_provenance: 'zero_no_data',
        provenance: 'hybrid', test_method: 'LLNL UCRL-52997 Table 8-7 CJ-Constrained JWL Estimate @ 1.42 g/cm³',
        category: 'JWL Detonation Gas Presets', reference: 'Dobratz, B. M. LLNL Explosives Handbook UCRL-52997, Table 8-7 (Explosive D, 1.42 g/cc, estimated fit)'
    },
    'C-4 (Composition 4)': {
        density: 1601.0, youngs_modulus: 5.5e9, poissons_ratio: 0.36, yield_stress: 15.0e6, hardening_modulus: 80.0e6, failure_strain: 0.10, tensile_failure_stress: 4.0e6,
        jc_A: 15.0e6, jc_B: 50.0e6, jc_n: 0.35, jc_C: 0.010, jc_m: 1.00, T_melt: 450.0, T_room: 293.0, Cp: 1300.0, mg_gamma0: 0.90, mg_c0: 2500.0, mg_s: 1.60,
        composition: 'C-4', rho: 1601.0, detonation_energy: 5.621e6, det_vel: 8193.0, jwl_A: 609.77e9, jwl_B: 12.95e9, jwl_R1: 4.50, jwl_R2: 1.40, jwl_omega: 0.25,
        ideal_gamma: 1.40, ideal_rho_0: 1601.0, ideal_e_0: 5.621e6,
        // Real Empirical Afterburn Data (9% polyisobutylene binder aerobic combustion, LLNL UCRL-52997, Ornellas 1982)
        afterburn_enabled: true, afterburn_energy: 8.58e6, afterburn_fuel_fraction: 0.28, afterburn_stoich_ratio: 2.50, afterburn_ignition_temp: 600.0, afterburn_tau_chem: 1.2e-5, afterburn_c_mix: 50.0, afterburn_provenance: 'real_calibrated',
        provenance: 'experimental', test_method: 'Cylinder Expansion Test (1-inch & 2-inch) + Detonation Calorimetry',
        category: 'JWL Detonation Gas Presets', reference: 'Lee, Hornig & Kury, UCRL-50422 (1968); Dobratz UCRL-52997 (1985)'
    },
    'Composition B (Comp B)': {
        density: 1717.0, youngs_modulus: 7.2e9, poissons_ratio: 0.34, yield_stress: 35.0e6, hardening_modulus: 70.0e6, failure_strain: 0.15, tensile_failure_stress: 40.0e6,
        jc_A: 35.0e6, jc_B: 70.0e6, jc_n: 0.30, jc_C: 0.010, jc_m: 1.00, T_melt: 354.0, T_room: 293.0, Cp: 1050.0, mg_gamma0: 0.72, mg_c0: 2450.0, mg_s: 1.95,
        composition: 'Comp B', rho: 1717.0, detonation_energy: 4.95e6, det_vel: 7980.0, jwl_A: 524.2e9, jwl_B: 7.678e9, jwl_R1: 4.20, jwl_R2: 1.10, jwl_omega: 0.34,
        ideal_gamma: 1.40, ideal_rho_0: 1717.0, ideal_e_0: 4.95e6,
        // Real Empirical Afterburn Data (60% RDX / 40% TNT calorimetry, Ornellas 1982, Dobratz 1985)
        afterburn_enabled: true, afterburn_energy: 8.31e6, afterburn_fuel_fraction: 0.26, afterburn_stoich_ratio: 2.40, afterburn_ignition_temp: 600.0, afterburn_tau_chem: 1.0e-5, afterburn_c_mix: 50.0, afterburn_provenance: 'real_calibrated',
        provenance: 'experimental', test_method: 'Cylinder Expansion Test (1-inch & 2-inch) + Detonation Calorimetry',
        category: 'JWL Detonation Gas Presets', reference: 'Dobratz & Crawford, LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    'PETN (Pentaerythritol Tetranitrate)': {
        density: 1770.0, youngs_modulus: 13.5e9, poissons_ratio: 0.30, yield_stress: 38.0e6, hardening_modulus: 240.0e6, failure_strain: 0.04, tensile_failure_stress: 9.0e6,
        jc_A: 38.0e6, jc_B: 110.0e6, jc_n: 0.32, jc_C: 0.010, jc_m: 1.00, T_melt: 414.0, T_room: 293.0, Cp: 1120.0, mg_gamma0: 1.05, mg_c0: 2800.0, mg_s: 1.65,
        composition: 'PETN', rho: 1770.0, detonation_energy: 5.706e6, det_vel: 8300.0, jwl_A: 617e9, jwl_B: 16.926e9, jwl_R1: 4.40, jwl_R2: 1.20, jwl_omega: 0.25,
        ideal_gamma: 1.40, ideal_rho_0: 1770.0, ideal_e_0: 5.706e6,
        // Real Empirical Afterburn Data (Nearly oxygen balanced OB = -10.1%, minor heat release, Dobratz 1985)
        afterburn_enabled: true, afterburn_energy: 2.00e6, afterburn_fuel_fraction: 0.08, afterburn_stoich_ratio: 1.50, afterburn_ignition_temp: 600.0, afterburn_tau_chem: 1.0e-5, afterburn_c_mix: 50.0, afterburn_provenance: 'real_calibrated',
        provenance: 'experimental', test_method: 'Cylinder Expansion Test (1-inch @ 1.77 g/cm³) + Detonation Calorimetry',
        category: 'JWL Detonation Gas Presets', reference: 'Dobratz & Crawford, LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    'HMX (Octogen / EDC37)': {
        density: 1891.0, youngs_modulus: 18.0e9, poissons_ratio: 0.28, yield_stress: 55.0e6, hardening_modulus: 380.0e6, failure_strain: 0.03, tensile_failure_stress: 14.0e6,
        jc_A: 55.0e6, jc_B: 160.0e6, jc_n: 0.28, jc_C: 0.010, jc_m: 1.00, T_melt: 550.0, T_room: 293.0, Cp: 1020.0, mg_gamma0: 1.15, mg_c0: 3000.0, mg_s: 1.70,
        composition: 'HMX', rho: 1891.0, detonation_energy: 5.553e6, det_vel: 9110.0, jwl_A: 778.3e9, jwl_B: 7.071e9, jwl_R1: 4.20, jwl_R2: 1.00, jwl_omega: 0.30,
        ideal_gamma: 1.40, ideal_rho_0: 1891.0, ideal_e_0: 5.553e6,
        // NO AFTERBURN DATA AVAILABLE: Afterburn explicitly disabled (zero afterburn)
        afterburn_enabled: false, afterburn_energy: 0.0, afterburn_fuel_fraction: 0.0, afterburn_stoich_ratio: 0.0, afterburn_ignition_temp: 0.0, afterburn_tau_chem: 0.0, afterburn_c_mix: 0.0, afterburn_provenance: 'zero_no_data',
        provenance: 'experimental', test_method: 'Cylinder Expansion Test (1-inch @ 1.891 g/cm³)',
        category: 'JWL Detonation Gas Presets', reference: 'Dobratz & Crawford, LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    'RDX (Hexogen / Cyclonite)': {
        // HYBRID FIT (not a published set): LLNL Explosives Handbook UCRL-52997 has no pure-RDX JWL. A,B were solved so the CJ state matches handbook D(1.80 g/cc) = 8775 m/s (interpolated from D = 8.70 at 1.77 and 8.80 at 1.81 km/s) and Pcj = 35.0 GPa (handbook measured 33.8 GPa at 1.767 g/cc, scaled by rho*D^2). E0 = 10.1 GPa comes from cylinder-energy similarity to PETN/Cyclotol (RDX Ecyl 1.60 MJ/kg). R1,R2,omega are the mean of the neighbouring handbook sets (PETN, HMX, C-4, Cyclotol). The cylinder test does not pin B/R2/omega: alternative fits fall within about 5% in released energy.
        density: 1800.0, youngs_modulus: 15.0e9, poissons_ratio: 0.29, yield_stress: 42.0e6, hardening_modulus: 270.0e6, failure_strain: 0.03, tensile_failure_stress: 10.5e6,
        jc_A: 42.0e6, jc_B: 130.0e6, jc_n: 0.31, jc_C: 0.010, jc_m: 1.00, T_melt: 477.0, T_room: 293.0, Cp: 1070.0, mg_gamma0: 1.10, mg_c0: 2840.0, mg_s: 1.67,
        composition: 'RDX', rho: 1800.0, detonation_energy: 5.611e6, det_vel: 8775.0, jwl_A: 799.9e9, jwl_B: 7.59e9, jwl_R1: 4.40, jwl_R2: 1.20, jwl_omega: 0.30,
        ideal_gamma: 1.40, ideal_rho_0: 1800.0, ideal_e_0: 5.611e6,
        // Real Empirical Afterburn Data (OB = -21.6%, LLNL UCRL-52997, Ornellas 1982)
        afterburn_enabled: true, afterburn_energy: 5.60e6, afterburn_fuel_fraction: 0.18, afterburn_stoich_ratio: 2.10, afterburn_ignition_temp: 600.0, afterburn_tau_chem: 1.0e-5, afterburn_c_mix: 50.0, afterburn_provenance: 'real_calibrated',
        category: 'JWL Detonation Gas Presets', provenance: 'hybrid', test_method: 'CJ-Constrained JWL Fit to LLNL UCRL-52997 RDX D, Pcj & Cylinder Energy',
        reference: 'Fitted to LLNL Explosives Handbook UCRL-52997 RDX D, Pcj and cylinder-energy data (see comment)'
    },
    'PBX 9501': {
        density: 1840.0, youngs_modulus: 9.0e9, poissons_ratio: 0.35, yield_stress: 45.0e6, hardening_modulus: 90.0e6, failure_strain: 0.10, tensile_failure_stress: 55.0e6,
        jc_A: 45.0e6, jc_B: 90.0e6, jc_n: 0.30, jc_C: 0.010, jc_m: 1.00, T_melt: 550.0, T_room: 293.0, Cp: 1080.0, mg_gamma0: 0.68, mg_c0: 2600.0, mg_s: 1.90,
        composition: 'PBX 9501', rho: 1840.0, detonation_energy: 5.543e6, det_vel: 8800.0, jwl_A: 852.4e9, jwl_B: 18.02e9, jwl_R1: 4.55, jwl_R2: 1.30, jwl_omega: 0.38,
        ideal_gamma: 1.40, ideal_rho_0: 1840.0, ideal_e_0: 5.543e6,
        // NO AFTERBURN DATA AVAILABLE: Afterburn explicitly disabled (zero afterburn)
        afterburn_enabled: false, afterburn_energy: 0.0, afterburn_fuel_fraction: 0.0, afterburn_stoich_ratio: 0.0, afterburn_ignition_temp: 0.0, afterburn_tau_chem: 0.0, afterburn_c_mix: 0.0, afterburn_provenance: 'zero_no_data',
        provenance: 'experimental', test_method: 'Cylinder Expansion Test (1-inch & 2-inch @ 1.84 g/cm³)',
        category: 'JWL Detonation Gas Presets', reference: 'Gibbs & Popolato, LASL Explosive Property Data (1980); Dobratz UCRL-52997 (1985)'
    },
    'PBX 9502': {
        density: 1895.0, youngs_modulus: 10.0e9, poissons_ratio: 0.35, yield_stress: 50.0e6, hardening_modulus: 100.0e6, failure_strain: 0.10, tensile_failure_stress: 60.0e6,
        jc_A: 50.0e6, jc_B: 100.0e6, jc_n: 0.30, jc_C: 0.010, jc_m: 1.00, T_melt: 623.0, T_room: 293.0, Cp: 1000.0, mg_gamma0: 0.65, mg_c0: 2050.0, mg_s: 2.12,
        // LLNL Explosives Handbook (UCRL-52997) Table 8-7, PBX-9502, rho0 1.895, CJ P = 30.2 GPa, JWL E0 = 7.07 GPa (= detonation_energy * rho)
        composition: 'PBX 9502', rho: 1895.0, detonation_energy: 3.731e6, det_vel: 7710.0, jwl_A: 460.3e9, jwl_B: 9.114e9, jwl_R1: 4.00, jwl_R2: 1.70, jwl_omega: 0.48,
        ideal_gamma: 1.40, ideal_rho_0: 1895.0, ideal_e_0: 3.731e6,
        // NO AFTERBURN DATA AVAILABLE: Afterburn explicitly disabled (zero afterburn)
        afterburn_enabled: false, afterburn_energy: 0.0, afterburn_fuel_fraction: 0.0, afterburn_stoich_ratio: 0.0, afterburn_ignition_temp: 0.0, afterburn_tau_chem: 0.0, afterburn_c_mix: 0.0, afterburn_provenance: 'zero_no_data',
        provenance: 'experimental', test_method: 'Cylinder Expansion Test (UCRL-52997 Table 8-7 @ 1.895 g/cm³)',
        category: 'JWL Detonation Gas Presets', reference: 'Dobratz & Crawford, LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    'LX-04': {
        density: 1865.0, youngs_modulus: 8.5e9, poissons_ratio: 0.35, yield_stress: 40.0e6, hardening_modulus: 85.0e6, failure_strain: 0.10, tensile_failure_stress: 48.0e6,
        jc_A: 40.0e6, jc_B: 85.0e6, jc_n: 0.30, jc_C: 0.010, jc_m: 1.00, T_melt: 550.0, T_room: 293.0, Cp: 1060.0, mg_gamma0: 0.70, mg_c0: 2580.0, mg_s: 1.88,
        composition: 'LX-04', rho: 1865.0, detonation_energy: 5.094e6, det_vel: 8470.0, jwl_A: 836.4e9, jwl_B: 12.98e9, jwl_R1: 4.62, jwl_R2: 1.25, jwl_omega: 0.42,
        ideal_gamma: 1.40, ideal_rho_0: 1865.0, ideal_e_0: 5.094e6,
        // NO AFTERBURN DATA AVAILABLE: Afterburn explicitly disabled (zero afterburn)
        afterburn_enabled: false, afterburn_energy: 0.0, afterburn_fuel_fraction: 0.0, afterburn_stoich_ratio: 0.0, afterburn_ignition_temp: 0.0, afterburn_tau_chem: 0.0, afterburn_c_mix: 0.0, afterburn_provenance: 'zero_no_data',
        provenance: 'experimental', test_method: 'Cylinder Expansion Test (1-inch @ 1.865 g/cm³)',
        category: 'JWL Detonation Gas Presets', reference: 'Dobratz & Crawford, LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    'LX-07': {
        density: 1865.0, youngs_modulus: 8.6e9, poissons_ratio: 0.35, yield_stress: 42.0e6, hardening_modulus: 86.0e6, failure_strain: 0.10, tensile_failure_stress: 50.0e6,
        jc_A: 42.0e6, jc_B: 86.0e6, jc_n: 0.30, jc_C: 0.010, jc_m: 1.00, T_melt: 550.0, T_room: 293.0, Cp: 1060.0, mg_gamma0: 0.70, mg_c0: 2600.0, mg_s: 1.88,
        composition: 'LX-07', rho: 1865.0, detonation_energy: 5.362e6, det_vel: 8640.0, jwl_A: 871e9, jwl_B: 13.9e9, jwl_R1: 4.60, jwl_R2: 1.15, jwl_omega: 0.30,
        ideal_gamma: 1.40, ideal_rho_0: 1865.0, ideal_e_0: 5.362e6,
        // NO AFTERBURN DATA AVAILABLE: Afterburn explicitly disabled (zero afterburn)
        afterburn_enabled: false, afterburn_energy: 0.0, afterburn_fuel_fraction: 0.0, afterburn_stoich_ratio: 0.0, afterburn_ignition_temp: 0.0, afterburn_tau_chem: 0.0, afterburn_c_mix: 0.0, afterburn_provenance: 'zero_no_data',
        provenance: 'experimental', test_method: 'Cylinder Expansion Test (1-inch @ 1.865 g/cm³)',
        category: 'JWL Detonation Gas Presets', reference: 'Dobratz & Crawford, LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    'LX-10': {
        density: 1865.0, youngs_modulus: 8.8e9, poissons_ratio: 0.35, yield_stress: 43.0e6, hardening_modulus: 88.0e6, failure_strain: 0.10, tensile_failure_stress: 51.0e6,
        jc_A: 43.0e6, jc_B: 88.0e6, jc_n: 0.30, jc_C: 0.010, jc_m: 1.00, T_melt: 550.0, T_room: 293.0, Cp: 1060.0, mg_gamma0: 0.70, mg_c0: 2610.0, mg_s: 1.88,
        composition: 'LX-10', rho: 1865.0, detonation_energy: 5.576e6, det_vel: 8820.0, jwl_A: 880.7e9, jwl_B: 18.36e9, jwl_R1: 4.62, jwl_R2: 1.32, jwl_omega: 0.38,
        ideal_gamma: 1.40, ideal_rho_0: 1865.0, ideal_e_0: 5.576e6,
        // NO AFTERBURN DATA AVAILABLE: Afterburn explicitly disabled (zero afterburn)
        afterburn_enabled: false, afterburn_energy: 0.0, afterburn_fuel_fraction: 0.0, afterburn_stoich_ratio: 0.0, afterburn_ignition_temp: 0.0, afterburn_tau_chem: 0.0, afterburn_c_mix: 0.0, afterburn_provenance: 'zero_no_data',
        provenance: 'experimental', test_method: 'Cylinder Expansion Test (1-inch & 2-inch @ 1.865 g/cm³)',
        category: 'JWL Detonation Gas Presets', reference: 'Dobratz & Crawford, LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    'LX-14': {
        density: 1835.0, youngs_modulus: 8.8e9, poissons_ratio: 0.35, yield_stress: 44.0e6, hardening_modulus: 88.0e6, failure_strain: 0.10, tensile_failure_stress: 52.0e6,
        jc_A: 44.0e6, jc_B: 88.0e6, jc_n: 0.30, jc_C: 0.010, jc_m: 1.00, T_melt: 550.0, T_room: 293.0, Cp: 1060.0, mg_gamma0: 0.70, mg_c0: 2620.0, mg_s: 1.88,
        composition: 'LX-14', rho: 1835.0, detonation_energy: 5.559e6, det_vel: 8800.0, jwl_A: 826.1e9, jwl_B: 17.24e9, jwl_R1: 4.55, jwl_R2: 1.32, jwl_omega: 0.38,
        ideal_gamma: 1.40, ideal_rho_0: 1835.0, ideal_e_0: 5.559e6,
        // NO AFTERBURN DATA AVAILABLE: Afterburn explicitly disabled (zero afterburn)
        afterburn_enabled: false, afterburn_energy: 0.0, afterburn_fuel_fraction: 0.0, afterburn_stoich_ratio: 0.0, afterburn_ignition_temp: 0.0, afterburn_tau_chem: 0.0, afterburn_c_mix: 0.0, afterburn_provenance: 'zero_no_data',
        provenance: 'experimental', test_method: 'Cylinder Expansion Test (1-inch @ 1.835 g/cm³)',
        category: 'JWL Detonation Gas Presets', reference: 'Dobratz & Crawford, LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    'LX-17': {
        density: 1900.0, youngs_modulus: 10.5e9, poissons_ratio: 0.35, yield_stress: 52.0e6, hardening_modulus: 105.0e6, failure_strain: 0.10, tensile_failure_stress: 62.0e6,
        jc_A: 52.0e6, jc_B: 105.0e6, jc_n: 0.30, jc_C: 0.010, jc_m: 1.00, T_melt: 623.0, T_room: 293.0, Cp: 990.0, mg_gamma0: 0.64, mg_c0: 2020.0, mg_s: 2.15,
        // LLNL Explosives Handbook (UCRL-52997) Table 8-7, LX-17-0, rho0 1.900, CJ P = 30.0 GPa, JWL E0 = 6.9 GPa (= detonation_energy * rho)
        composition: 'LX-17', rho: 1900.0, detonation_energy: 3.632e6, det_vel: 7600.0, jwl_A: 446e9, jwl_B: 1.339e9, jwl_R1: 3.85, jwl_R2: 1.03, jwl_omega: 0.46,
        ideal_gamma: 1.40, ideal_rho_0: 1900.0, ideal_e_0: 3.632e6,
        // NO AFTERBURN DATA AVAILABLE: Afterburn explicitly disabled (zero afterburn)
        afterburn_enabled: false, afterburn_energy: 0.0, afterburn_fuel_fraction: 0.0, afterburn_stoich_ratio: 0.0, afterburn_ignition_temp: 0.0, afterburn_tau_chem: 0.0, afterburn_c_mix: 0.0, afterburn_provenance: 'zero_no_data',
        provenance: 'experimental', test_method: 'Cylinder Expansion Test (UCRL-52997 Table 8-7 @ 1.900 g/cm³)',
        category: 'JWL Detonation Gas Presets', reference: 'Dobratz & Crawford, LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    'Pentolite 50/50': {
        density: 1700.0, youngs_modulus: 9.0e9, poissons_ratio: 0.32, yield_stress: 28.0e6, hardening_modulus: 160.0e6, failure_strain: 0.06, tensile_failure_stress: 7.0e6,
        jc_A: 28.0e6, jc_B: 85.0e6, jc_n: 0.33, jc_C: 0.010, jc_m: 1.00, T_melt: 373.0, T_room: 293.0, Cp: 1200.0, mg_gamma0: 0.98, mg_c0: 2600.0, mg_s: 1.60,
        composition: 'Pentolite 50/50', rho: 1700.0, detonation_energy: 4.765e6, det_vel: 7530.0, jwl_A: 540.94e9, jwl_B: 9.3726e9, jwl_R1: 4.50, jwl_R2: 1.10, jwl_omega: 0.35,
        ideal_gamma: 1.40, ideal_rho_0: 1700.0, ideal_e_0: 4.765e6,
        // Real Empirical Afterburn Data (50% PETN / 50% TNT, LASL Data, Ornellas 1982)
        afterburn_enabled: true, afterburn_energy: 6.35e6, afterburn_fuel_fraction: 0.22, afterburn_stoich_ratio: 2.08, afterburn_ignition_temp: 810.0, afterburn_tau_chem: 1.0e-5, afterburn_c_mix: 50.0, afterburn_provenance: 'real_calibrated',
        provenance: 'experimental', test_method: 'Cylinder Expansion Test (1-inch @ 1.70 g/cm³) + Detonation Calorimetry',
        category: 'JWL Detonation Gas Presets', reference: 'Dobratz & Crawford, LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    'Tetryl': {
        density: 1730.0, youngs_modulus: 11.0e9, poissons_ratio: 0.31, yield_stress: 32.0e6, hardening_modulus: 180.0e6, failure_strain: 0.05, tensile_failure_stress: 8.0e6,
        jc_A: 32.0e6, jc_B: 95.0e6, jc_n: 0.32, jc_C: 0.010, jc_m: 1.00, T_melt: 402.0, T_room: 293.0, Cp: 1150.0, mg_gamma0: 0.95, mg_c0: 2700.0, mg_s: 1.65,
        // LLNL Explosives Handbook (UCRL-52997) Table 8-7, Tetryl, rho0 1.73, CJ P = 28.5 GPa, JWL E0 = 8.2 GPa (= detonation_energy * rho)
        composition: 'Tetryl', rho: 1730.0, detonation_energy: 4.74e6, det_vel: 7910.0, jwl_A: 586.8e9, jwl_B: 10.671e9, jwl_R1: 4.40, jwl_R2: 1.20, jwl_omega: 0.18,
        ideal_gamma: 1.40, ideal_rho_0: 1730.0, ideal_e_0: 4.74e6,
        // Real Empirical Afterburn Data (Oxygen-deficient aromatic explosive OB = -47.4%, Dobratz 1985)
        afterburn_enabled: true, afterburn_energy: 7.80e6, afterburn_fuel_fraction: 0.25, afterburn_stoich_ratio: 2.30, afterburn_ignition_temp: 830.0, afterburn_tau_chem: 1.1e-5, afterburn_c_mix: 50.0, afterburn_provenance: 'real_calibrated',
        provenance: 'experimental', test_method: 'Cylinder Expansion Test (UCRL-52997 Table 8-7 @ 1.73 g/cm³)',
        category: 'JWL Detonation Gas Presets', reference: 'Dobratz & Crawford, LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    'Nitromethane': {
        density: 1128.0, youngs_modulus: 2.0e9, poissons_ratio: 0.45, yield_stress: 1.0e6, hardening_modulus: 5.0e6, failure_strain: 0.50, tensile_failure_stress: 0.5e6,
        jc_A: 1.0e6, jc_B: 5.0e6, jc_n: 0.10, jc_C: 0.010, jc_m: 1.00, T_melt: 244.0, T_room: 293.0, Cp: 1730.0, mg_gamma0: 0.90, mg_c0: 1650.0, mg_s: 1.63,
        composition: 'Nitromethane', rho: 1128.0, detonation_energy: 4.521e6, det_vel: 6280.0, jwl_A: 209.2e9, jwl_B: 5.689e9, jwl_R1: 4.40, jwl_R2: 1.20, jwl_omega: 0.30,
        ideal_gamma: 1.40, ideal_rho_0: 1128.0, ideal_e_0: 4.521e6,
        // NO AFTERBURN DATA AVAILABLE: Afterburn explicitly disabled (zero afterburn)
        afterburn_enabled: false, afterburn_energy: 0.0, afterburn_fuel_fraction: 0.0, afterburn_stoich_ratio: 0.0, afterburn_ignition_temp: 0.0, afterburn_tau_chem: 0.0, afterburn_c_mix: 0.0, afterburn_provenance: 'zero_no_data',
        provenance: 'experimental', test_method: 'Copper-Tube Cylinder Expansion Test (1.128 g/cm³ Liquid Nitromethane)',
        category: 'JWL Detonation Gas Presets', reference: 'Lee et al., JWL Equation of State Parameters for High Explosives / Dobratz UCRL-52997 (1985)'
    },
    'Nitromethane (Liquid HE)': {
        density: 1128.0, youngs_modulus: 2.0e9, poissons_ratio: 0.45, yield_stress: 1.0e6, hardening_modulus: 5.0e6, failure_strain: 0.50, tensile_failure_stress: 0.5e6,
        jc_A: 1.0e6, jc_B: 5.0e6, jc_n: 0.10, jc_C: 0.010, jc_m: 1.00, T_melt: 244.0, T_room: 293.0, Cp: 1730.0, mg_gamma0: 0.90, mg_c0: 1650.0, mg_s: 1.63,
        composition: 'Nitromethane', rho: 1128.0, detonation_energy: 4.521e6, det_vel: 6280.0, jwl_A: 209.2e9, jwl_B: 5.689e9, jwl_R1: 4.40, jwl_R2: 1.20, jwl_omega: 0.30,
        ideal_gamma: 1.40, ideal_rho_0: 1128.0, ideal_e_0: 4.521e6,
        // NO AFTERBURN DATA AVAILABLE: Afterburn explicitly disabled (zero afterburn)
        afterburn_enabled: false, afterburn_energy: 0.0, afterburn_fuel_fraction: 0.0, afterburn_stoich_ratio: 0.0, afterburn_ignition_temp: 0.0, afterburn_tau_chem: 0.0, afterburn_c_mix: 0.0, afterburn_provenance: 'zero_no_data',
        provenance: 'experimental', test_method: 'Copper-Tube Cylinder Expansion Test (1.128 g/cm³ Liquid Nitromethane)',
        category: 'JWL Detonation Gas Presets', reference: 'Lee et al., JWL Equation of State Parameters for High Explosives / Dobratz UCRL-52997 (1985)'
    },
    // Ideal Gas Blast Equivalents
    'TNT (Ideal Gas Equivalent)': {
        density: 1630.0, youngs_modulus: 1.0e9, poissons_ratio: 0.35, yield_stress: 1.0e6, hardening_modulus: 0.0, failure_strain: 1.0, tensile_failure_stress: 1.0e6,
        jc_A: 1.0e6, jc_B: 0.0, jc_n: 0.0, jc_C: 0.0, jc_m: 1.0, T_melt: 1000.0, T_room: 293.0, Cp: 1000.0, mg_gamma0: 1.40, mg_c0: 340.0, mg_s: 0.0,
        composition: 'TNT', rho: 1630.0, ideal_gamma: 1.40, ideal_rho_0: 1630.0, ideal_e_0: 4.294e6,
        provenance: 'hybrid', test_method: 'Calorimetric Heat of Detonation Mapped to Constant-Gamma Ideal Gas Balloon Charge',
        category: 'Ideal Gas Blast Presets', reference: 'Dobratz UCRL-52997 (1985) / Kinney & Graham Explosive Shocks in Air (1985)'
    },
    'C-4 (Ideal Gas Equivalent)': {
        density: 1601.0, youngs_modulus: 1.0e9, poissons_ratio: 0.35, yield_stress: 1.0e6, hardening_modulus: 0.0, failure_strain: 1.0, tensile_failure_stress: 1.0e6,
        jc_A: 1.0e6, jc_B: 0.0, jc_n: 0.0, jc_C: 0.0, jc_m: 1.0, T_melt: 1000.0, T_room: 293.0, Cp: 1000.0, mg_gamma0: 1.40, mg_c0: 340.0, mg_s: 0.0,
        composition: 'C-4', rho: 1601.0, ideal_gamma: 1.40, ideal_rho_0: 1601.0, ideal_e_0: 5.621e6,
        provenance: 'hybrid', test_method: 'Calorimetric Heat of Detonation Mapped to Constant-Gamma Ideal Gas Balloon Charge',
        category: 'Ideal Gas Blast Presets', reference: 'Dobratz & Crawford, LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    'Composition B (Ideal Gas Equivalent)': {
        density: 1717.0, youngs_modulus: 1.0e9, poissons_ratio: 0.35, yield_stress: 1.0e6, hardening_modulus: 0.0, failure_strain: 1.0, tensile_failure_stress: 1.0e6,
        jc_A: 1.0e6, jc_B: 0.0, jc_n: 0.0, jc_C: 0.0, jc_m: 1.0, T_melt: 1000.0, T_room: 293.0, Cp: 1000.0, mg_gamma0: 1.40, mg_c0: 340.0, mg_s: 0.0,
        composition: 'Composition B', rho: 1717.0, ideal_gamma: 1.40, ideal_rho_0: 1717.0, ideal_e_0: 4.95e6,
        provenance: 'hybrid', test_method: 'Calorimetric Heat of Detonation Mapped to Constant-Gamma Ideal Gas Balloon Charge',
        category: 'Ideal Gas Blast Presets', reference: 'Dobratz & Crawford, LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    'PETN (Ideal Gas Equivalent)': {
        density: 1770.0, youngs_modulus: 1.0e9, poissons_ratio: 0.35, yield_stress: 1.0e6, hardening_modulus: 0.0, failure_strain: 1.0, tensile_failure_stress: 1.0e6,
        jc_A: 1.0e6, jc_B: 0.0, jc_n: 0.0, jc_C: 0.0, jc_m: 1.0, T_melt: 1000.0, T_room: 293.0, Cp: 1000.0, mg_gamma0: 1.40, mg_c0: 340.0, mg_s: 0.0,
        composition: 'PETN', rho: 1770.0, ideal_gamma: 1.40, ideal_rho_0: 1770.0, ideal_e_0: 5.706e6,
        provenance: 'hybrid', test_method: 'Calorimetric Heat of Detonation Mapped to Constant-Gamma Ideal Gas Balloon Charge',
        category: 'Ideal Gas Blast Presets', reference: 'Dobratz & Crawford, LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    'HMX (Ideal Gas Equivalent)': {
        density: 1891.0, youngs_modulus: 1.0e9, poissons_ratio: 0.35, yield_stress: 1.0e6, hardening_modulus: 0.0, failure_strain: 1.0, tensile_failure_stress: 1.0e6,
        jc_A: 1.0e6, jc_B: 0.0, jc_n: 0.0, jc_C: 0.0, jc_m: 1.0, T_melt: 1000.0, T_room: 293.0, Cp: 1000.0, mg_gamma0: 1.40, mg_c0: 340.0, mg_s: 0.0,
        composition: 'HMX', rho: 1891.0, ideal_gamma: 1.40, ideal_rho_0: 1891.0, ideal_e_0: 5.553e6,
        provenance: 'hybrid', test_method: 'Calorimetric Heat of Detonation Mapped to Constant-Gamma Ideal Gas Balloon Charge',
        category: 'Ideal Gas Blast Presets', reference: 'Dobratz & Crawford, LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    'RDX (Ideal Gas Equivalent)': {
        density: 1800.0, youngs_modulus: 1.0e9, poissons_ratio: 0.35, yield_stress: 1.0e6, hardening_modulus: 0.0, failure_strain: 1.0, tensile_failure_stress: 1.0e6,
        jc_A: 1.0e6, jc_B: 0.0, jc_n: 0.0, jc_C: 0.0, jc_m: 1.0, T_melt: 1000.0, T_room: 293.0, Cp: 1000.0, mg_gamma0: 1.40, mg_c0: 340.0, mg_s: 0.0,
        composition: 'RDX', rho: 1800.0, ideal_gamma: 1.40, ideal_rho_0: 1800.0, ideal_e_0: 5.611e6,
        provenance: 'hybrid', test_method: 'Calorimetric Heat of Detonation Mapped to Constant-Gamma Ideal Gas Balloon Charge',
        category: 'Ideal Gas Blast Presets', reference: 'Dobratz & Crawford, LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    'PBX 9501 (Ideal Gas Equivalent)': {
        density: 1840.0, youngs_modulus: 1.0e9, poissons_ratio: 0.35, yield_stress: 1.0e6, hardening_modulus: 0.0, failure_strain: 1.0, tensile_failure_stress: 1.0e6,
        jc_A: 1.0e6, jc_B: 0.0, jc_n: 0.0, jc_C: 0.0, jc_m: 1.0, T_melt: 1000.0, T_room: 293.0, Cp: 1000.0, mg_gamma0: 1.40, mg_c0: 340.0, mg_s: 0.0,
        composition: 'PBX 9501', rho: 1840.0, ideal_gamma: 1.40, ideal_rho_0: 1840.0, ideal_e_0: 5.543e6,
        provenance: 'hybrid', test_method: 'Calorimetric Heat of Detonation Mapped to Constant-Gamma Ideal Gas Balloon Charge',
        category: 'Ideal Gas Blast Presets', reference: 'Dobratz & Crawford, LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    'PBX 9502 (Ideal Gas Equivalent)': {
        density: 1895.0, youngs_modulus: 1.0e9, poissons_ratio: 0.35, yield_stress: 1.0e6, hardening_modulus: 0.0, failure_strain: 1.0, tensile_failure_stress: 1.0e6,
        jc_A: 1.0e6, jc_B: 0.0, jc_n: 0.0, jc_C: 0.0, jc_m: 1.0, T_melt: 1000.0, T_room: 293.0, Cp: 1000.0, mg_gamma0: 1.40, mg_c0: 340.0, mg_s: 0.0,
        composition: 'PBX 9502', rho: 1895.0, ideal_gamma: 1.40, ideal_rho_0: 1895.0, ideal_e_0: 3.731e6,
        provenance: 'hybrid', test_method: 'Calorimetric Heat of Detonation Mapped to Constant-Gamma Ideal Gas Balloon Charge',
        category: 'Ideal Gas Blast Presets', reference: 'Dobratz & Crawford, LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    'Nitromethane (Ideal Gas Equivalent)': {
        density: 1128.0, youngs_modulus: 1.0e9, poissons_ratio: 0.35, yield_stress: 1.0e6, hardening_modulus: 0.0, failure_strain: 1.0, tensile_failure_stress: 1.0e6,
        jc_A: 1.0e6, jc_B: 0.0, jc_n: 0.0, jc_C: 0.0, jc_m: 1.0, T_melt: 1000.0, T_room: 293.0, Cp: 1000.0, mg_gamma0: 1.40, mg_c0: 340.0, mg_s: 0.0,
        composition: 'Nitromethane', rho: 1128.0, ideal_gamma: 1.40, ideal_rho_0: 1128.0, ideal_e_0: 4.521e6,
        provenance: 'hybrid', test_method: 'Calorimetric Heat of Detonation Mapped to Constant-Gamma Ideal Gas Balloon Charge',
        category: 'Ideal Gas Blast Presets', reference: 'Dobratz & Crawford, LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    // Composition short-name aliases for robust lookups across legacy/solver keys
    'TNT': {
        density: 1630.0, youngs_modulus: 6.0e9, poissons_ratio: 0.35, yield_stress: 20.0e6, hardening_modulus: 120.0e6, failure_strain: 0.07, tensile_failure_stress: 5.0e6,
        jc_A: 20.0e6, jc_B: 60.0e6, jc_n: 0.38, jc_C: 0.010, jc_m: 1.00, T_melt: 354.0, T_room: 293.0, Cp: 1260.0, mg_gamma0: 0.92, mg_c0: 2470.0, mg_s: 1.59,
        composition: 'TNT', rho: 1630.0, detonation_energy: 4.294e6, det_vel: 6930.0, jwl_A: 371.2e9, jwl_B: 3.231e9, jwl_R1: 4.15, jwl_R2: 0.95, jwl_omega: 0.30,
        ideal_gamma: 1.40, ideal_rho_0: 1630.0, ideal_e_0: 4.294e6,
        afterburn_enabled: true, afterburn_energy: 1.071e7, afterburn_fuel_fraction: 0.35, afterburn_stoich_ratio: 2.67, afterburn_ignition_temp: 600.0, afterburn_tau_chem: 1.0e-5, afterburn_c_mix: 50.0, afterburn_provenance: 'real_calibrated',
        provenance: 'experimental', test_method: 'Cylinder Expansion Test (1-inch & 2-inch) + Detonation Calorimetry (Ornellas 1982)',
        category: 'JWL Detonation Gas Presets', reference: 'Dobratz, B. M. LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    'C-4': {
        density: 1601.0, youngs_modulus: 5.5e9, poissons_ratio: 0.36, yield_stress: 15.0e6, hardening_modulus: 80.0e6, failure_strain: 0.10, tensile_failure_stress: 4.0e6,
        jc_A: 15.0e6, jc_B: 50.0e6, jc_n: 0.35, jc_C: 0.010, jc_m: 1.00, T_melt: 450.0, T_room: 293.0, Cp: 1300.0, mg_gamma0: 0.90, mg_c0: 2500.0, mg_s: 1.60,
        composition: 'C-4', rho: 1601.0, detonation_energy: 5.621e6, det_vel: 8193.0, jwl_A: 609.77e9, jwl_B: 12.95e9, jwl_R1: 4.50, jwl_R2: 1.40, jwl_omega: 0.25,
        ideal_gamma: 1.40, ideal_rho_0: 1601.0, ideal_e_0: 5.621e6,
        afterburn_enabled: true, afterburn_energy: 8.58e6, afterburn_fuel_fraction: 0.28, afterburn_stoich_ratio: 2.50, afterburn_ignition_temp: 600.0, afterburn_tau_chem: 1.2e-5, afterburn_c_mix: 50.0, afterburn_provenance: 'real_calibrated',
        provenance: 'experimental', test_method: 'Cylinder Expansion Test (1-inch & 2-inch) + Detonation Calorimetry',
        category: 'JWL Detonation Gas Presets', reference: 'Lee, Hornig & Kury, UCRL-50422 (1968); Dobratz UCRL-52997 (1985)'
    },
    'Composition B': {
        density: 1717.0, youngs_modulus: 7.2e9, poissons_ratio: 0.34, yield_stress: 35.0e6, hardening_modulus: 70.0e6, failure_strain: 0.15, tensile_failure_stress: 40.0e6,
        jc_A: 35.0e6, jc_B: 70.0e6, jc_n: 0.30, jc_C: 0.010, jc_m: 1.00, T_melt: 354.0, T_room: 293.0, Cp: 1050.0, mg_gamma0: 0.72, mg_c0: 2450.0, mg_s: 1.95,
        composition: 'Comp B', rho: 1717.0, detonation_energy: 4.95e6, det_vel: 7980.0, jwl_A: 524.2e9, jwl_B: 7.678e9, jwl_R1: 4.20, jwl_R2: 1.10, jwl_omega: 0.34,
        ideal_gamma: 1.40, ideal_rho_0: 1717.0, ideal_e_0: 4.95e6,
        afterburn_enabled: true, afterburn_energy: 8.31e6, afterburn_fuel_fraction: 0.26, afterburn_stoich_ratio: 2.40, afterburn_ignition_temp: 600.0, afterburn_tau_chem: 1.0e-5, afterburn_c_mix: 50.0, afterburn_provenance: 'real_calibrated',
        provenance: 'experimental', test_method: 'Cylinder Expansion Test (1-inch & 2-inch) + Detonation Calorimetry',
        category: 'JWL Detonation Gas Presets', reference: 'Dobratz & Crawford, LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    'PETN': {
        density: 1770.0, youngs_modulus: 13.5e9, poissons_ratio: 0.30, yield_stress: 38.0e6, hardening_modulus: 240.0e6, failure_strain: 0.04, tensile_failure_stress: 9.0e6,
        jc_A: 38.0e6, jc_B: 110.0e6, jc_n: 0.32, jc_C: 0.010, jc_m: 1.00, T_melt: 414.0, T_room: 293.0, Cp: 1120.0, mg_gamma0: 1.05, mg_c0: 2800.0, mg_s: 1.65,
        composition: 'PETN', rho: 1770.0, detonation_energy: 5.706e6, det_vel: 8300.0, jwl_A: 617e9, jwl_B: 16.926e9, jwl_R1: 4.40, jwl_R2: 1.20, jwl_omega: 0.25,
        ideal_gamma: 1.40, ideal_rho_0: 1770.0, ideal_e_0: 5.706e6,
        afterburn_enabled: true, afterburn_energy: 2.00e6, afterburn_fuel_fraction: 0.08, afterburn_stoich_ratio: 1.50, afterburn_ignition_temp: 600.0, afterburn_tau_chem: 1.0e-5, afterburn_c_mix: 50.0, afterburn_provenance: 'real_calibrated',
        provenance: 'experimental', test_method: 'Cylinder Expansion Test (1-inch @ 1.77 g/cm³) + Detonation Calorimetry',
        category: 'JWL Detonation Gas Presets', reference: 'Dobratz & Crawford, LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    'HMX': {
        density: 1891.0, youngs_modulus: 18.0e9, poissons_ratio: 0.28, yield_stress: 55.0e6, hardening_modulus: 380.0e6, failure_strain: 0.03, tensile_failure_stress: 14.0e6,
        jc_A: 55.0e6, jc_B: 160.0e6, jc_n: 0.28, jc_C: 0.010, jc_m: 1.00, T_melt: 550.0, T_room: 293.0, Cp: 1020.0, mg_gamma0: 1.15, mg_c0: 3000.0, mg_s: 1.70,
        composition: 'HMX', rho: 1891.0, detonation_energy: 5.553e6, det_vel: 9110.0, jwl_A: 778.3e9, jwl_B: 7.071e9, jwl_R1: 4.20, jwl_R2: 1.00, jwl_omega: 0.30,
        ideal_gamma: 1.40, ideal_rho_0: 1891.0, ideal_e_0: 5.553e6,
        afterburn_enabled: false, afterburn_energy: 0.0, afterburn_fuel_fraction: 0.0, afterburn_stoich_ratio: 0.0, afterburn_ignition_temp: 0.0, afterburn_tau_chem: 0.0, afterburn_c_mix: 0.0, afterburn_provenance: 'zero_no_data',
        provenance: 'experimental', test_method: 'Cylinder Expansion Test (1-inch @ 1.891 g/cm³)',
        category: 'JWL Detonation Gas Presets', reference: 'Dobratz & Crawford, LLNL Explosives Handbook UCRL-52997 (1985)'
    },
    'RDX': {
        // HYBRID FIT (not a published set): LLNL Explosives Handbook UCRL-52997 has no pure-RDX JWL. A,B were solved so the CJ state matches handbook D(1.80 g/cc) = 8775 m/s (interpolated from D = 8.70 at 1.77 and 8.80 at 1.81 km/s) and Pcj = 35.0 GPa (handbook measured 33.8 GPa at 1.767 g/cc, scaled by rho*D^2). E0 = 10.1 GPa comes from cylinder-energy similarity to PETN/Cyclotol (RDX Ecyl 1.60 MJ/kg). R1,R2,omega are the mean of the neighbouring handbook sets (PETN, HMX, C-4, Cyclotol). The cylinder test does not pin B/R2/omega: alternative fits fall within about 5% in released energy.
        density: 1800.0, youngs_modulus: 15.0e9, poissons_ratio: 0.29, yield_stress: 42.0e6, hardening_modulus: 270.0e6, failure_strain: 0.03, tensile_failure_stress: 10.5e6,
        jc_A: 42.0e6, jc_B: 130.0e6, jc_n: 0.31, jc_C: 0.010, jc_m: 1.00, T_melt: 477.0, T_room: 293.0, Cp: 1070.0, mg_gamma0: 1.10, mg_c0: 2840.0, mg_s: 1.67,
        composition: 'RDX', rho: 1800.0, detonation_energy: 5.611e6, det_vel: 8775.0, jwl_A: 799.9e9, jwl_B: 7.59e9, jwl_R1: 4.40, jwl_R2: 1.20, jwl_omega: 0.30,
        ideal_gamma: 1.40, ideal_rho_0: 1800.0, ideal_e_0: 5.611e6,
        afterburn_enabled: true, afterburn_energy: 5.60e6, afterburn_fuel_fraction: 0.18, afterburn_stoich_ratio: 2.10, afterburn_ignition_temp: 600.0, afterburn_tau_chem: 1.0e-5, afterburn_c_mix: 50.0, afterburn_provenance: 'real_calibrated',
        category: 'JWL Detonation Gas Presets', provenance: 'hybrid', test_method: 'CJ-Constrained JWL Fit to LLNL UCRL-52997 RDX D, Pcj & Cylinder Energy',
        reference: 'Fitted to LLNL Explosives Handbook UCRL-52997 RDX D, Pcj and cylinder-energy data (see comment)'
    },
    // --- Hyperelastic Elastomers & Rubbers ---
    'Silicone Rubber (Yeoh)': {
        density: 1100.0, youngs_modulus: 2.5e6, poissons_ratio: 0.495,
        yield_stress: 5.0e6, hardening_modulus: 0.0, failure_strain: 2.5, tensile_failure_stress: 8.0e6,
        yeoh_c10: 0.28e6, yeoh_c20: -0.015e6, yeoh_c30: 0.003e6, k_bulk: 50.0e6,
        jc_A: 5.0e6, jc_B: 0.0, jc_n: 0.0, jc_C: 0.0, jc_m: 1.0,
        T_melt: 550.0, T_room: 293.0, Cp: 1400.0, mg_gamma0: 1.10, mg_c0: 1050.0, mg_s: 1.50,
        provenance: 'experimental', test_method: 'Uniaxial/Biaxial/Planar Tension Yeoh Cubic I1 Invariant Fit',
        category: 'Hyperelastic Elastomers & Rubbers', reference: 'Yeoh, Rubber Chem. Technol. 63 (1990) 792-805'
    },
    'Natural Rubber (Yeoh)': {
        density: 950.0, youngs_modulus: 3.0e6, poissons_ratio: 0.498,
        yield_stress: 6.0e6, hardening_modulus: 0.0, failure_strain: 4.0, tensile_failure_stress: 15.0e6,
        yeoh_c10: 0.40e6, yeoh_c20: -0.02e6, yeoh_c30: 0.005e6, k_bulk: 80.0e6,
        jc_A: 6.0e6, jc_B: 0.0, jc_n: 0.0, jc_C: 0.0, jc_m: 1.0,
        T_melt: 450.0, T_room: 293.0, Cp: 1800.0, mg_gamma0: 1.05, mg_c0: 1200.0, mg_s: 1.60,
        provenance: 'experimental', test_method: 'Treloar / Yeoh Vulcanized Natural Rubber Multi-Mode Stretch Calibration',
        category: 'Hyperelastic Elastomers & Rubbers', reference: 'Yeoh, Rubber Chem. Technol. 66 (1993) 754-771; Treloar (1944)'
    },
    'Fluorosilicone Rubber (Yeoh)': {
        density: 1400.0, youngs_modulus: 3.5e6, poissons_ratio: 0.495,
        yield_stress: 5.5e6, hardening_modulus: 0.0, failure_strain: 2.2, tensile_failure_stress: 9.0e6,
        yeoh_c10: 0.35e6, yeoh_c20: -0.018e6, yeoh_c30: 0.004e6, k_bulk: 65.0e6,
        jc_A: 5.5e6, jc_B: 0.0, jc_n: 0.0, jc_C: 0.0, jc_m: 1.0,
        T_melt: 520.0, T_room: 293.0, Cp: 1300.0, mg_gamma0: 1.15, mg_c0: 1100.0, mg_s: 1.55,
        provenance: 'experimental', test_method: 'MIL-R-25988 Aerospace Fluorosilicone Elastomer Uniaxial/Planar Tension Fit',
        category: 'Hyperelastic Elastomers & Rubbers', reference: 'MIL-R-25988 / Yeoh (1993) Fluorosilicone Elastomer Characterization'
    },
    'Nitrile Rubber (Mooney-Rivlin)': {
        density: 1200.0, youngs_modulus: 4.0e6, poissons_ratio: 0.496,
        yield_stress: 8.0e6, hardening_modulus: 0.0, failure_strain: 3.0, tensile_failure_stress: 12.0e6,
        mr_c10: 0.55e6, mr_c01: 0.14e6, k_bulk: 60.0e6,
        jc_A: 8.0e6, jc_B: 0.0, jc_n: 0.0, jc_C: 0.0, jc_m: 1.0,
        T_melt: 480.0, T_room: 293.0, Cp: 1600.0, mg_gamma0: 1.12, mg_c0: 1150.0, mg_s: 1.58,
        provenance: 'experimental', test_method: 'Uniaxial & Equibiaxial Extension Two-Term Mooney-Rivlin Fit (NBR 70 Shore A)',
        category: 'Hyperelastic Elastomers & Rubbers', reference: 'Mooney, J. Appl. Phys. 11 (1940) 582; Rivlin, Phil. Trans. R. Soc. A 241 (1948) 379'
    },
    'Chloroprene Rubber (Mooney-Rivlin)': {
        density: 1250.0, youngs_modulus: 3.5e6, poissons_ratio: 0.495,
        yield_stress: 7.0e6, hardening_modulus: 0.0, failure_strain: 3.2, tensile_failure_stress: 10.0e6,
        mr_c10: 0.45e6, mr_c01: 0.12e6, k_bulk: 55.0e6,
        jc_A: 7.0e6, jc_B: 0.0, jc_n: 0.0, jc_C: 0.0, jc_m: 1.0,
        T_melt: 490.0, T_room: 293.0, Cp: 1550.0, mg_gamma0: 1.10, mg_c0: 1120.0, mg_s: 1.55,
        provenance: 'experimental', test_method: 'Polychloroprene (Neoprene) Bearing Pad Uniaxial/Shear Mooney-Rivlin Calibration',
        category: 'Hyperelastic Elastomers & Rubbers', reference: 'Treloar (1975) The Physics of Rubber Elasticity / DuPont Neoprene Data'
    },
    // --- Concrete Damage Plasticity (CDP) ---
    'Structural Concrete C30 (CDP)': {
        density: 2400.0, youngs_modulus: 31.0e9, poissons_ratio: 0.20,
        yield_stress: 30.0e6, hardening_modulus: 0.0, failure_strain: 0.015, tensile_failure_stress: 3.0e6,
        cdp_f_t0: 3.0e6, cdp_f_c0: 30.0e6, cdp_g_f: 120.0, cdp_l_ch: 0.05,
        jc_A: 30.0e6, jc_B: 0.0, jc_n: 0.0, jc_C: 0.0, jc_m: 1.0,
        T_melt: 1500.0, T_room: 293.0, Cp: 1000.0, mg_gamma0: 0.85, mg_c0: 2500.0, mg_s: 1.40,
        provenance: 'experimental', test_method: 'Uniaxial Cyclic Tension/Compression & Hillerborg Crack-Band Fracture Energy (C30)',
        category: 'Concrete & Masonry Strength Grades', reference: 'Lubliner et al., Int. J. Solids Struct. 25 (1989) 299-326; Lee & Fenves, J. Eng. Mech. 124 (1998) 892-900'
    },
    // --- Hill48 Orthotropic Plasticity ---
    'Rolled Armor Steel (Hill48)': {
        density: 7850.0, youngs_modulus: 210.0e9, poissons_ratio: 0.30,
        yield_stress: 940.0e6, hardening_modulus: 1.3e9, failure_strain: 0.18, tensile_failure_stress: 1100.0e6,
        hill_F: 0.50, hill_G: 0.50, hill_H: 0.50, hill_L: 1.50, hill_M: 1.50, hill_N: 1.50, hill_sigma_y0: 940.0e6,
        jc_A: 940.0e6, jc_B: 675.0e6, jc_n: 0.235, jc_C: 0.0115, jc_m: 0.96, jc_d1: 0.065, jc_d2: 3.18, jc_d3: -2.18, jc_d4: 0.0018, jc_d5: 0.65,
        T_melt: 1773.0, T_room: 293.0, Cp: 470.0, mg_gamma0: 1.81, mg_c0: 4570.0, mg_s: 1.49,
        provenance: 'experimental', test_method: 'Directional Rolling / Through-Thickness Orthotropic Yield Anisotropy Calibration (Hill 1948 / MIL-A-12560 RHA)',
        category: 'Structural & Military Steels', reference: 'Hill, Proc. Roy. Soc. London A193 (1948) 281-297; Meyer & Kleponis, ARL-TR-2528 (2001)'
    },
    // --- Tait Water & Hydrodynamic Fluid Presets ---
    'Liquid Water (Isentropic Modified Tait)': {
        density: 1000.0, youngs_modulus: 2.2e9, poissons_ratio: 0.499,
        yield_stress: 0.0, hardening_modulus: 0.0, failure_strain: 10.0, tensile_failure_stress: 0.0,
        jc_A: 0.0, jc_B: 0.0, jc_n: 0.0, jc_C: 0.0, jc_m: 0.0,
        T_melt: 273.15, T_room: 293.15, Cp: 4184.0, mg_gamma0: 0.28, mg_c0: 1482.0, mg_s: 1.75,
        tait_B: 3.039e8, tait_gamma: 7.15, tait_rho0: 1000.0, tait_c0: 1482.0,
        tait_p_cav: 0.0, tait_p0: 101325.0, tait_viscosity: 1.002e-3, tait_gruneisen: 0.28,
        tait_variant: 0, tait_variant_str: 'Isentropic',
        bulk_viscosity_b1: 0.06, bulk_viscosity_b2: 1.20,
        provenance: 'experimental', test_method: 'Underwater Explosion (UNDEX) Acoustic & High-Pressure Isentropic Compression (Cole 1948)',
        category: 'Tait Water & Hydrodynamic Fluids', reference: 'Cole (1948) Underwater Explosions, Princeton Univ. Press; Ridah (1988)'
    },
    'Liquid Water (Caloric Near-Field Tait)': {
        density: 1000.0, youngs_modulus: 2.2e9, poissons_ratio: 0.499,
        yield_stress: 0.0, hardening_modulus: 0.0, failure_strain: 10.0, tensile_failure_stress: 0.0,
        jc_A: 0.0, jc_B: 0.0, jc_n: 0.0, jc_C: 0.0, jc_m: 0.0,
        T_melt: 273.15, T_room: 293.15, Cp: 4184.0, mg_gamma0: 0.28, mg_c0: 1482.0, mg_s: 1.75,
        tait_B: 3.039e8, tait_gamma: 7.15, tait_rho0: 1000.0, tait_c0: 1482.0,
        tait_p_cav: 0.0, tait_p0: 101325.0, tait_viscosity: 1.002e-3, tait_gruneisen: 0.28,
        tait_variant: 1, tait_variant_str: 'CaloricGruneisen',
        bulk_viscosity_b1: 0.06, bulk_viscosity_b2: 1.20,
        provenance: 'experimental', test_method: 'Near-Field UNDEX Shock-Heating Caloric Gruneisen Tait Formulation',
        category: 'Tait Water & Hydrodynamic Fluids', reference: 'Kirkwood & Bethe (1942) OSRD Report 588; Cole (1948)'
    },
    'Liquid Water (Shock Hugoniot Tait)': {
        density: 1000.0, youngs_modulus: 2.2e9, poissons_ratio: 0.499,
        yield_stress: 0.0, hardening_modulus: 0.0, failure_strain: 10.0, tensile_failure_stress: 0.0,
        jc_A: 0.0, jc_B: 0.0, jc_n: 0.0, jc_C: 0.0, jc_m: 0.0,
        T_melt: 273.15, T_room: 293.15, Cp: 4184.0, mg_gamma0: 0.28, mg_c0: 1482.0, mg_s: 1.75,
        tait_B: 3.039e8, tait_gamma: 7.15, tait_rho0: 1000.0, tait_c0: 1482.0,
        tait_p_cav: 0.0, tait_p0: 101325.0, tait_viscosity: 1.002e-3, tait_gruneisen: 0.28,
        tait_variant: 2, tait_variant_str: 'ShockHugoniot',
        bulk_viscosity_b1: 0.06, bulk_viscosity_b2: 1.20,
        provenance: 'experimental', test_method: 'Planar Shock Wave Us-Up Hugoniot in Liquid Water (c0 = 1482 m/s, s = 1.75)',
        category: 'Tait Water & Hydrodynamic Fluids', reference: 'Marsh (1980) LASL Shock Hugoniot Data; Rice & Walsh (1957)'
    },
    'Seawater (Isentropic Tait, 35 PSU)': {
        density: 1025.0, youngs_modulus: 2.34e9, poissons_ratio: 0.499,
        yield_stress: 0.0, hardening_modulus: 0.0, failure_strain: 10.0, tensile_failure_stress: 0.0,
        jc_A: 0.0, jc_B: 0.0, jc_n: 0.0, jc_C: 0.0, jc_m: 0.0,
        T_melt: 271.25, T_room: 293.15, Cp: 3993.0, mg_gamma0: 0.29, mg_c0: 1512.0, mg_s: 1.72,
        tait_B: 3.120e8, tait_gamma: 7.15, tait_rho0: 1025.0, tait_c0: 1512.0,
        tait_p_cav: 0.0, tait_p0: 101325.0, tait_viscosity: 1.080e-3, tait_gruneisen: 0.29,
        tait_variant: 0, tait_variant_str: 'Isentropic',
        bulk_viscosity_b1: 0.06, bulk_viscosity_b2: 1.20,
        provenance: 'experimental', test_method: 'UNESCO EOS-80 Standard Seawater (35 PSU, 20°C) Acoustic & High-Pressure Compression',
        category: 'Tait Water & Hydrodynamic Fluids', reference: 'Millero, Chen, Bradshaw & Schleicher, Deep Sea Res. 27A (1980) 255-264'
    }
};

// ============================================================================
// Lee-Tarver Ignition & Growth presets (published LLNL calibrations)
// ============================================================================
// Source constants are kept in the PUBLISHED cm-g-us-Mbar system so every number can be checked
// against the paper. They are converted to strict SI in exactly ONE place (llnlLeeTarverToSI):
//     I[1/s]            = I[1/us] * 1e6
//     G[1/(s Pa^n)]     = G[1/(us Mbar^n)] * 1e6 * (1e-11)^n
//     A, B [Pa]         = A, B [Mbar] * 1e11        Cv [Pa/K] = Cv [Mbar/K] * 1e11
//     rho [kg/m^3]      = rho [g/cm^3] * 1000       e0 [J/kg] = E0[Mbar] * 1e11 / rho[kg/m^3]
const MBAR_TO_PA = 1.0e11;
const PER_US_TO_PER_S = 1.0e6;

interface LLNLLeeTarverSource {
    rho_gcc: number;
    unreactedJWL: { A: number; B: number; R1: number; R2: number; omega: number; Cv: number; T0: number };
    productJWL: { A: number; B: number; R1: number; R2: number; omega: number; E0: number };
    rate: { I: number; a: number; b: number; x: number; Fig: number;
            G1: number; c: number; d: number; y: number; FG1: number;
            G2: number; e: number; g: number; z: number; FG2: number };
    shearModulusMbar: number;
    yieldStrengthMbar: number;
    det_vel: number;       // m/s, LASL Explosive Property Data (not part of the LLNL rate table)
    reference: string;
    test_method: string;
    provenance: 'experimental' | 'hybrid';
}

function llnlGToSI(G: number, n: number): number {
    return G * PER_US_TO_PER_S * Math.pow(1.0 / MBAR_TO_PA, n);
}

function llnlLeeTarverToSI(src: LLNLLeeTarverSource, category: string): MPMMaterialParams {
    const rho = src.rho_gcc * 1000.0;
    const G = src.shearModulusMbar * MBAR_TO_PA;
    const nu = 0.25; // Poisson ratio is NOT published for these calibrations; documented assumption.
    const u = src.unreactedJWL, p = src.productJWL, r = src.rate;
    return {
        density: rho,
        jc_A: 2.0e6, jc_B: 10.0e6, jc_n: 0.40, jc_C: 0.02, jc_m: 1.0, T_melt: 477.0, mg_gamma0: 1.0, mg_c0: 2500.0, mg_s: 1.5, // inert here: solid_model = Unreacted JWL; shared-schema placeholders (hidden in UI)
        youngs_modulus: 2.0 * G * (1.0 + nu), poissons_ratio: nu,
        yield_stress: src.yieldStrengthMbar * MBAR_TO_PA, hardening_modulus: 0.0,
        failure_strain: 0.10, tensile_failure_stress: 55.0e6,
        T_room: u.T0, Cp: 1000.0,
        det_vel: src.det_vel, detonation_energy: p.E0 * MBAR_TO_PA / rho,
        burn_zone_cells: 4, tau_burn_min: 1.0e-7,
        jwl_A: p.A * MBAR_TO_PA, jwl_B: p.B * MBAR_TO_PA, jwl_R1: p.R1, jwl_R2: p.R2, jwl_omega: p.omega,
        jwlr_A: u.A * MBAR_TO_PA, jwlr_B: u.B * MBAR_TO_PA, jwlr_R1: u.R1, jwlr_R2: u.R2,
        jwlr_omega: u.omega, jwlr_Cv: u.Cv * MBAR_TO_PA, jwlr_T0: u.T0,
        lt_I: r.I * PER_US_TO_PER_S, lt_a: r.a, lt_b: r.b, lt_x: r.x, lt_F_ig_max: r.Fig,
        lt_G1: llnlGToSI(r.G1, r.y), lt_c: r.c, lt_d: r.d, lt_y: r.y, lt_F_G1_max: r.FG1,
        lt_G2: llnlGToSI(r.G2, r.z), lt_e: r.e, lt_g: r.g, lt_z: r.z, lt_F_G2_min: r.FG2,
        mixture_rule: 'Pressure Equilibrium (Volume Additive)',
        afterburn_enabled: false, afterburn_energy: 0.0, afterburn_fuel_fraction: 0.0, afterburn_stoich_ratio: 0.0,
        afterburn_ignition_temp: 0.0, afterburn_tau_chem: 0.0, afterburn_c_mix: 0.0, afterburn_provenance: 'zero_no_data',
        provenance: src.provenance, reference: src.reference, test_method: src.test_method,
        solid_model: 'Unreacted JWL (Lee-Tarver)', burn_model: 'Lee-Tarver 3-Stage ODE', product_model: 'JWL Product Gas',
        category
    };
}

const LLNL_UNREACTED_RDX_FAMILY = { A: 778.1, B: -0.05031, R1: 11.3, R2: 1.13, omega: 0.8938, Cv: 2.487e-5, T0: 298.0 };

const LEE_TARVER_SOURCES: Record<string, LLNLLeeTarverSource> = {
    'PBX 9501 (LLNL Ignition & Growth)': {
        rho_gcc: 1.838,
        unreactedJWL: { A: 7320.0, B: -0.052654, R1: 14.1, R2: 1.41, omega: 0.8867, Cv: 2.7806e-5, T0: 298.0 },
        productJWL: { A: 16.689, B: 0.5969, R1: 5.9, R2: 2.1, omega: 0.45, E0: 0.095 },
        rate: { I: 1.4e11, a: 0.0, b: 0.667, x: 20.0, Fig: 0.3,
                G1: 130.0, c: 0.667, d: 0.277, y: 2.0, FG1: 0.5,
                G2: 400.0, e: 0.333, g: 1.0, z: 2.0, FG2: 0.5 },
        shearModulusMbar: 0.0354, yieldStrengthMbar: 0.002, det_vel: 8800.0,
        reference: 'Tarver, Forbes, Garcia & Urtiew, UCRL-JC-141967, Table 1 (rates, EOS, shear/yield); detonation velocity from Gibbs & Popolato LASL Explosive Property Data',
        test_method: 'Embedded manganin gauges, 101 mm gas gun, 25 C and 50 C',
        provenance: 'experimental'
    },
    'C-4 (LLNL Ignition & Growth)': {
        rho_gcc: 1.601,
        unreactedJWL: LLNL_UNREACTED_RDX_FAMILY,
        productJWL: { A: 6.0977, B: 0.1295, R1: 4.5, R2: 1.4, omega: 0.25, E0: 0.09 },
        rate: { I: 4.0e6, a: 0.0367, b: 0.667, x: 7.0, Fig: 0.022,
                G1: 140.0, c: 0.667, d: 0.333, y: 2.0, FG1: 1.0,
                G2: 0.0, e: 0.667, g: 0.667, z: 3.0, FG2: 0.0 },
        shearModulusMbar: 0.0354, yieldStrengthMbar: 0.002, det_vel: 8040.0,
        reference: 'Urtiew, Vandersall, Tarver, Garcia et al., UCRL-CONF-223847, Table 2 (25 C C-4); detonation velocity from LASL Explosive Property Data',
        test_method: 'Embedded manganin gauges, disc targets, 2.2-4.2 GPa',
        provenance: 'experimental'
    },
    'Composition B (LLNL Ignition & Growth, PARTIAL)': {
        rho_gcc: 1.717,
        unreactedJWL: LLNL_UNREACTED_RDX_FAMILY,
        productJWL: { A: 5.242, B: 0.07678, R1: 4.2, R2: 1.1, omega: 0.5, E0: 0.085 },
        rate: { I: 4.0e6, a: 0.0367, b: 0.667, x: 7.0, Fig: 0.022,
                G1: 140.0, c: 0.667, d: 0.333, y: 2.0, FG1: 0.7,
                G2: 1000.0, e: 0.222, g: 1.0, z: 3.0, FG2: 0.0 },
        shearModulusMbar: 0.0354, yieldStrengthMbar: 0.002, det_vel: 7980.0,
        reference: 'Urtiew, Vandersall, Tarver, Garcia et al., UCRL-CONF-223847, Table 4 (25 C Comp B); detonation velocity from LASL Explosive Property Data. '
            + 'PARTIAL: the paper releases 70% of the chemical energy at the RDX rates and 30% at the slower TNT rate; this model has a single reaction progress variable, so the energy is released at the combined rate and the 70/30 split is NOT represented.',
        test_method: 'Embedded manganin gauges, wedge targets, 3.8-6.8 GPa',
        provenance: 'hybrid'
    },
    'PBX 9501 (LLNL Ignition & Growth, Low-Pressure <3 GPa, PARTIAL)': {
        rho_gcc: 1.832,
        // The extractable text of the low-pressure paper omits its JWL table; the EOS below are the PBX 9501 constants of UCRL-JC-141967 (same 95/2.5/2.5 HMX formulation).
        unreactedJWL: { A: 7320.0, B: -0.052654, R1: 14.1, R2: 1.41, omega: 0.8867, Cv: 2.7806e-5, T0: 298.0 },
        productJWL: { A: 16.689, B: 0.5969, R1: 5.9, R2: 2.1, omega: 0.45, E0: 0.095 },
        rate: { I: 2.0e4, a: 0.0819, b: 0.667, x: 4.0, Fig: 0.02,
                G1: 285.0, c: 0.667, d: 0.667, y: 2.0, FG1: 0.5,
                G2: 320.0, e: 0.333, g: 1.0, z: 3.0, FG2: 0.5 },
        shearModulusMbar: 0.0354, yieldStrengthMbar: 0.002, det_vel: 8800.0,
        reference: 'Chidester, Thompson, Vandersall, Idar, Tarver, Garcia & Urtiew, UCRL-CONF-231820, Table 1 (rate constants, rho0 = 1.832, shear/yield); detonation velocity from LASL Explosive Property Data. '
            + 'PARTIAL: unreacted/product JWL constants are NOT printed in the supplied paper text and are reused from UCRL-JC-141967 (same formulation).',
        test_method: 'Embedded manganin gauges, 101 mm and 155 mm gas guns, 0.9-2.6 GPa input pressure',
        provenance: 'hybrid'
    },
    'LX-17 (LANL Ignition & Growth, PARTIAL)': {
        rho_gcc: 1.0 / 0.525,
        unreactedJWL: { A: 632.07, B: -0.04472, R1: 11.3, R2: 1.13, omega: 0.8938, Cv: 2.487e-5, T0: 298.0 },
        productJWL: { A: 13.454, B: 0.6727, R1: 6.2, R2: 2.2, omega: 0.5, E0: 0.069 },
        rate: { I: 4.4e5, a: 0.22, b: 2.0 / 3.0, x: 7.0, Fig: 0.3,
                G1: 0.6, c: 2.0 / 3.0, d: 0.11, y: 1.0, FG1: 0.5,
                G2: 400.0, e: 1.0 / 3.0, g: 1.0, z: 3.0, FG2: 0.5 },
        shearModulusMbar: 0.0354, yieldStrengthMbar: 0.002, det_vel: 7596.0,
        reference: 'Gustavsen/Sheffield et al., LA-UR-01-3339 (embedded EM gauges, TATB), Tables 1-2 and Eq. 5 (EOS, I, G1, G2, a, x, z, exponents, D_CJ = 0.7596 cm/us). '
            + 'PARTIAL: the paper does not publish F_ig_max / F_G1_max / F_G2_min (set to the PBX 9501 LLNL values), shear modulus and yield strength (PBX 9501 values reused), and uses V0 = 0.525 cm3/g.',
        test_method: 'Embedded electromagnetic particle-velocity gauges, sustained-shock gas gun, 8-20 GPa',
        provenance: 'hybrid'
    },
    'PBX 9502 (LANL Ignition & Growth, PARTIAL)': {
        rho_gcc: 1.0 / 0.531,
        unreactedJWL: { A: 632.07, B: -0.04472, R1: 11.3, R2: 1.13, omega: 0.8938, Cv: 2.487e-5, T0: 298.0 },
        productJWL: { A: 13.454, B: 0.6727, R1: 6.2, R2: 2.2, omega: 0.5, E0: 0.069 },
        rate: { I: 4.4e5, a: 0.214, b: 2.0 / 3.0, x: 7.0, Fig: 0.3,
                G1: 0.6, c: 2.0 / 3.0, d: 0.11, y: 1.0, FG1: 0.5,
                G2: 400.0, e: 1.0 / 3.0, g: 1.0, z: 3.0, FG2: 0.5 },
        shearModulusMbar: 0.0354, yieldStrengthMbar: 0.002, det_vel: 7596.0,
        reference: 'Gustavsen/Sheffield et al., LA-UR-01-3339 (embedded EM gauges, TATB), Tables 1-2 and Eq. 5 (EOS, I, G1, G2, a, x, z, exponents, D_CJ = 0.7596 cm/us). '
            + 'PARTIAL: the paper does not publish F_ig_max / F_G1_max / F_G2_min (set to the PBX 9501 LLNL values), shear modulus and yield strength (PBX 9501 values reused), and uses V0 = 0.531 cm3/g.',
        test_method: 'Embedded electromagnetic particle-velocity gauges, sustained-shock gas gun, 8-20 GPa',
        provenance: 'hybrid'
    }
};

for (const [name, src] of Object.entries(LEE_TARVER_SOURCES)) {
    MPM_MATERIAL_PRESETS[name] = llnlLeeTarverToSI(src, 'Lee-Tarver Ignition & Growth Presets');
}

function estimateCohesiveFractureEnergy(name: string, p: Record<string, any>): number {
    if (typeof p.cohesive_fracture_energy === 'number' && p.cohesive_fracture_energy > 0) return p.cohesive_fracture_energy;
    if (typeof p.cdp_g_f === 'number' && p.cdp_g_f > 0) return p.cdp_g_f;
    if (typeof p.G_f === 'number' && p.G_f > 0) return p.G_f;
    const n = (name + ' ' + (p.category || '')).toLowerCase();
    if (n.includes('mortar') || n.includes('masonry') || n.includes('brick')) return 65.0;
    if (n.includes('concrete') || n.includes('uhpc')) return n.includes('uhpc') || n.includes('high') ? 160.0 : 120.0;
    if (n.includes('ceramic') || n.includes('alumina') || n.includes('sic') || n.includes('glass') || n.includes('sapphire')) return 40.0;
    if (n.includes('granite') || n.includes('limestone') || n.includes('basalt') || n.includes('sandstone') || n.includes('rock')) return 150.0;
    if (n.includes('sand') || n.includes('clay') || n.includes('soil') || n.includes('loam') || n.includes('silt')) return 25.0;
    if (n.includes('foam') || n.includes('rubber') || n.includes('neoprene') || n.includes('silicone')) return 800.0;
    if (n.includes('wood') || n.includes('timber') || n.includes('cfrp') || n.includes('kevlar') || n.includes('composite')) return 1200.0;
    if (n.includes('aluminum') || n.includes('aluminium') || n.includes('6061') || n.includes('7075') || n.includes('2024')) return 10000.0;
    if (n.includes('titanium') || n.includes('copper') || n.includes('brass') || n.includes('tungsten') || n.includes('inconel')) return 15000.0;
    if (n.includes('4063') || n.includes('4068') || n.includes('52100') || n.includes('ap m2') || n.includes('62 hrc') || n.includes('tool steel')) return 4500.0;
    if (n.includes('4340') || n.includes('4150') || n.includes('rha') || n.includes('armor') || n.includes('martensit')) return 12000.0;
    if (n.includes('steel') || n.includes('iron') || n.includes('a36') || n.includes('s275') || n.includes('s355')) return 18000.0;
    return 1000.0;
}

interface WeibullPresetDefaults {
    weibull_modulus: number;
    weibull_scale: number;
    weibull_ref_volume: number;
    weibull_corr_length: number;
}

function estimateWeibullHeterogeneityDefaults(name: string, p: Record<string, any>): WeibullPresetDefaults | null {
    const cat = String(p.category || '');
    const nl = name.toLowerCase();

    // Pure fluid / gas / detonation-product EOS presets do not undergo solid Weibull cleavage/fracture
    if (cat === 'Ideal Gas Presets' ||
        cat === 'JWL Detonation Gas Presets' ||
        cat === 'Ideal Gas Blast Presets' ||
        cat === 'Tait Water & Hydrodynamic Fluids' ||
        nl.includes('water (hydrodynamic') ||
        nl.includes('liquid water') ||
        nl.includes('seawater') ||
        nl.startsWith('nitromethane')) {
        return null;
    }

    // 1. Technical Ceramics & Armor Glasses (ASTM C1161 / C1239 Griffith 1 cm^3 reference volume)
    if (cat === 'Technical Ceramics & Armor Glasses' || nl.includes('tempered glass') || nl.includes('soda-lime') || nl.includes('fused silica')) {
        if (nl.includes('glass') || nl.includes('silica')) {
            return { weibull_modulus: 7.5, weibull_scale: 1.0, weibull_ref_volume: 1.0e-6, weibull_corr_length: 0.0015 };
        }
        if (nl.includes('b4c') || nl.includes('boron carbide')) {
            return { weibull_modulus: 9.5, weibull_scale: 1.0, weibull_ref_volume: 1.0e-6, weibull_corr_length: 0.0012 };
        }
        if (nl.includes('sic') || nl.includes('silicon carbide')) {
            return { weibull_modulus: 11.0, weibull_scale: 1.0, weibull_ref_volume: 1.0e-6, weibull_corr_length: 0.0015 };
        }
        if (nl.includes('tib2') || nl.includes('diboride')) {
            return { weibull_modulus: 11.5, weibull_scale: 1.0, weibull_ref_volume: 1.0e-6, weibull_corr_length: 0.0015 };
        }
        return { weibull_modulus: 10.5, weibull_scale: 1.0, weibull_ref_volume: 1.0e-6, weibull_corr_length: 0.0015 }; // Alumina 99.5%
    }

    // 2. Concrete & Masonry Strength Grades + RHT / K&C / CSCM / CDP Formulations (100 mm cube = 1.0e-3 m^3 Griffith reference)
    if (cat === 'Concrete & Masonry Strength Grades' || cat === 'Concrete & Geomaterial Formulations' || nl.includes('concrete') || nl.includes('masonry')) {
        if (nl.includes('uhpc') || nl.includes('ductal') || nl.includes('140') || nl.includes('c100')) {
            return { weibull_modulus: 12.0, weibull_scale: 1.0, weibull_ref_volume: 1.0e-3, weibull_corr_length: 0.0080 };
        }
        if (nl.includes('frc') || nl.includes('fiber-reinforced')) {
            return { weibull_modulus: 10.5, weibull_scale: 1.0, weibull_ref_volume: 1.0e-3, weibull_corr_length: 0.0200 };
        }
        if (nl.includes('c80') || nl.includes('c60') || nl.includes('c50') || nl.includes('high-strength') || nl.includes('high-performance')) {
            return { weibull_modulus: 9.5, weibull_scale: 1.0, weibull_ref_volume: 1.0e-3, weibull_corr_length: 0.0250 };
        }
        if (nl.includes('brick') || nl.includes('masonry') || nl.includes('aac') || nl.includes('aerated')) {
            return { weibull_modulus: 6.0, weibull_scale: 1.0, weibull_ref_volume: 1.0e-3, weibull_corr_length: 0.0400 };
        }
        if (nl.includes('c20') || nl.includes('low-strength')) {
            return { weibull_modulus: 7.0, weibull_scale: 1.0, weibull_ref_volume: 1.0e-3, weibull_corr_length: 0.0350 };
        }
        return { weibull_modulus: 8.0, weibull_scale: 1.0, weibull_ref_volume: 1.0e-3, weibull_corr_length: 0.0300 }; // C30/37 & C35/45
    }

    // 3. Soils, Intact Rocks & Ice
    if (cat === 'Soils, Rocks & Geomaterial Strengths') {
        if (nl.includes('granite')) return { weibull_modulus: 8.5, weibull_scale: 1.0, weibull_ref_volume: 1.0e-4, weibull_corr_length: 0.0250 };
        if (nl.includes('basalt'))  return { weibull_modulus: 9.5, weibull_scale: 1.0, weibull_ref_volume: 1.0e-4, weibull_corr_length: 0.0200 };
        if (nl.includes('limestone')) return { weibull_modulus: 9.0, weibull_scale: 1.0, weibull_ref_volume: 1.0e-4, weibull_corr_length: 0.0200 };
        if (nl.includes('sandstone')) return { weibull_modulus: 7.5, weibull_scale: 1.0, weibull_ref_volume: 1.0e-4, weibull_corr_length: 0.0250 };
        if (nl.includes('shale'))     return { weibull_modulus: 6.5, weibull_scale: 1.0, weibull_ref_volume: 1.0e-4, weibull_corr_length: 0.0300 };
        if (nl.includes('ice') || nl.includes('permafrost')) {
            return { weibull_modulus: 6.0, weibull_scale: 1.0, weibull_ref_volume: 1.0e-4, weibull_corr_length: 0.0250 };
        }
        // Unconsolidated soils (clay, sand, gravel, mud): scale-free frictional continuum
        return { weibull_modulus: 15.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0400 };
    }

    // 4. Crushable Foams & Cellular Absorbers
    if (cat === 'Crushable Foams & Cellular Absorbers') {
        if (nl.includes('honeycomb')) return { weibull_modulus: 18.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0050 };
        return { weibull_modulus: 15.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0040 };
    }

    // 5. Polymers, Thermoplastics, Composites, Elastomers & Bio-Surrogates
    if (cat === 'Polymers & High-Performance Thermoplastics' || cat === 'Hyperelastic Elastomers & Rubbers' || cat === 'Soft Materials, Bio-Surrogates & Composites') {
        if (nl.includes('pmma') || nl.includes('acrylic') || nl.includes('plexiglas')) {
            return { weibull_modulus: 10.0, weibull_scale: 1.0, weibull_ref_volume: 1.0e-6, weibull_corr_length: 0.0015 };
        }
        if (nl.includes('kevlar') || nl.includes('mmc') || nl.includes('al2o3') || nl.includes('al-ptfe')) {
            return { weibull_modulus: 16.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020 };
        }
        return { weibull_modulus: 26.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0025 };
    }

    // 6. Solid Unreacted & Reactive Explosives (PBX, Cast TNT/Comp B, ANFO)
    if (cat === 'Energetic Solids & Unreacted Explosives' ||
        cat === 'JWL Programmed Burn Presets' ||
        cat === 'CREST Reactive Burn Presets' ||
        cat === 'Lee-Tarver Ignition & Growth Presets') {
        if (nl.includes('anfo') || nl.includes('ammonal') || nl.includes('emulsion') || nl.includes('water gel')) {
            return { weibull_modulus: 10.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0040 };
        }
        if (nl.includes('c-4') || nl.includes('c-3') || nl.includes('pe-')) {
            return { weibull_modulus: 18.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0025 };
        }
        if (nl.includes('pbx') || nl.includes('lx-') || nl.includes('edc')) {
            return { weibull_modulus: 15.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020 };
        }
        return { weibull_modulus: 12.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0030 };
    }

    // 7. Light Alloys, Refractory Metals, Linear-Elastic Metals & Hill48 Rolled Armor
    if (nl.includes('tungsten (pure)') || nl.includes('beryllium')) {
        return { weibull_modulus: 16.0, weibull_scale: 1.0, weibull_ref_volume: 1.0e-7, weibull_corr_length: 0.0015 };
    }
    if (nl.includes('tungsten heavy') || nl.includes('depleted uranium') || nl.includes('bronze')) {
        return { weibull_modulus: 22.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0018 };
    }
    if (nl.includes('7075') || nl.includes('2024') || nl.includes('ti-6al-4v')) {
        return { weibull_modulus: 25.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020 };
    }
    if (nl.includes('copper') || nl.includes('brass') || nl.includes('tantalum') || nl.includes('1100') || nl.includes('lead') || nl.includes('nickel')) {
        return { weibull_modulus: 32.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0022 };
    }
    return { weibull_modulus: 28.0, weibull_scale: 1.0, weibull_ref_volume: 0.0, weibull_corr_length: 0.0020 };
}

for (const [name, preset] of Object.entries(MPM_MATERIAL_PRESETS)) {
    const p = preset as Record<string, any>;
    if (p.enable_cohesive_splitting === undefined) {
        p.enable_cohesive_splitting = false;
    }
    p.cohesive_fracture_energy = estimateCohesiveFractureEnergy(name, p);
    if (p.jc_d1 === undefined) p.jc_d1 = 0.0;
    if (p.jc_d2 === undefined) p.jc_d2 = 0.0;
    if (p.jc_d3 === undefined) p.jc_d3 = 0.0;
    if (p.jc_d4 === undefined) p.jc_d4 = 0.0;
    if (p.jc_d5 === undefined) p.jc_d5 = 0.0;
    const wDef = estimateWeibullHeterogeneityDefaults(name, p);
    if (wDef) {
        if (p.weibull_modulus === undefined) p.weibull_modulus = wDef.weibull_modulus;
        if (p.weibull_scale === undefined) p.weibull_scale = wDef.weibull_scale;
        if (p.weibull_ref_volume === undefined) p.weibull_ref_volume = wDef.weibull_ref_volume;
        if (p.weibull_corr_length === undefined) p.weibull_corr_length = wDef.weibull_corr_length;
    }
    const isMetalCategory = p.category === 'Structural & Military Steels' || p.category === 'Light Alloys & Refractory Metals';
    if (isMetalCategory && (Math.abs(p.jc_d1) > 0.0 || Math.abs(p.jc_d2) > 0.0)) {
        const dRef = Math.max(0.02, p.jc_d1 + p.jc_d2 * Math.exp(p.jc_d3 / 3.0));
        p.failure_strain = Number(dRef.toFixed(3));
    }
}

export function getConstitutiveModels(): string[] {
    return [
        'Hypoelastic',
        'Johnson-Cook + Mie-Grüneisen',
        'Steinberg-Guinan',
        'Linear Elastic',
        'Hyperelastic (Yeoh)',
        'Hyperelastic (Mooney-Rivlin)',
        'Hill48 Orthotropic',
        'Crushable Foam',
        'Johnson-Holmquist JH-2',
        'Concrete Damage Plasticity (CDP)',
        'RHT Concrete',
        'Karagozian & Case (K&C)',
        'CSCM Concrete',
        'Drucker-Prager',
        'Mohr-Coulomb',
        'Geological Cap (MAT_025)',
        'Hoek-Brown Rock',
        'Tait Water',
        'CREST Reactive Burn',
        'JWL Programmed Burn',
        'Lee-Tarver Ignition & Growth',
        'Ideal Gas',
        'JWL Detonation Gas',
        'Ideal Gas Charge'
    ];
}

export function getPresetsForConstitutiveModel(modelName: string): string[] {
    const solidCategories = [
        'Structural & Military Steels',
        'Light Alloys & Refractory Metals',
        'Concrete & Masonry Strength Grades',
        'Soils, Rocks & Geomaterial Strengths',
        'Soft Materials, Bio-Surrogates & Composites',
        'Polymers & High-Performance Thermoplastics',
        'Technical Ceramics & Armor Glasses',
        'Energetic Solids & Unreacted Explosives',
        'Hyperelastic Elastomers & Rubbers',
        'Crushable Foams & Cellular Absorbers'
    ];

    const getSolidPresets = () => {
        const list: string[] = [];
        for (const cat of MPM_MATERIAL_CATEGORIES) {
            if (solidCategories.includes(cat.category)) {
                list.push(...cat.presets);
            }
        }
        return list.concat(['Custom']);
    };

    switch (modelName) {
        case 'Hyperelastic (Yeoh)':
            return [
                'Silicone Rubber (Yeoh)',
                'Natural Rubber (Yeoh)',
                'Fluorosilicone Rubber (Yeoh)'
            ].concat(['Custom']);

        case 'Hyperelastic (Mooney-Rivlin)':
            return [
                'Nitrile Rubber (Mooney-Rivlin)',
                'Chloroprene Rubber (Mooney-Rivlin)'
            ].concat(['Custom']);

        case 'Crushable Foam':
            return (MPM_MATERIAL_CATEGORIES.find(c => c.category === 'Crushable Foams & Cellular Absorbers')?.presets || [])
                .concat(['Custom']);

        case 'Johnson-Holmquist JH-2':
            return (MPM_MATERIAL_CATEGORIES.find(c => c.category === 'Technical Ceramics & Armor Glasses')?.presets || [])
                .concat(['Custom']);

        case 'Steinberg-Guinan': {
            const sgPrimary = [
                'AISI 4340 Steel',
                'Stainless Steel 304',
                'Aluminum 6061-T6',
                'Copper (OFHC)',
                'Titanium Ti-6Al-4V',
                'Tantalum (Pure)',
                'Tungsten (Pure)'
            ];
            const metals = (MPM_MATERIAL_CATEGORIES.find(c => c.category === 'Structural & Military Steels')?.presets || [])
                .concat(MPM_MATERIAL_CATEGORIES.find(c => c.category === 'Light Alloys & Refractory Metals')?.presets || []);
            return Array.from(new Set([...sgPrimary, ...metals, 'Custom']));
        }

        case 'Concrete Damage Plasticity (CDP)':
            return [
                'Structural Concrete C30 (CDP)'
            ].concat(
                MPM_MATERIAL_CATEGORIES.find(c => c.category === 'Concrete & Masonry Strength Grades')?.presets || []
            ).concat(['Custom']);

        case 'Hill48 Orthotropic':
            return [
                'Rolled Armor Steel (Hill48)'
            ].concat(
                MPM_MATERIAL_CATEGORIES.find(c => c.category === 'Structural & Military Steels')?.presets || []
            ).concat(['Custom']);

        case 'Tait Water':
            return [
                'Liquid Water (Isentropic Modified Tait)',
                'Liquid Water (Caloric Near-Field Tait)',
                'Liquid Water (Shock Hugoniot Tait)',
                'Seawater (Isentropic Tait, 35 PSU)'
            ].concat(['Custom']);

        case 'Linear Elastic':
            return [
                'Structural Steel (A36)',
                'Steel S275',
                'Steel S355',
                'AISI 4150 Steel',
                'AISI 4340 Steel',
                'Krupp E22 Steel',
                'US Class 4 RHA (WWII AXS-488)',
                'Aluminum 6061-T6 (Elastic)',
                'Titanium Ti-6Al-4V (Elastic)',
                'Structural Concrete C30 (Elastic)',
                'Tempered Glass (Elastic)'
            ].concat(getSolidPresets().filter(p => !['Structural Steel (A36)', 'Steel S275', 'Steel S355', 'AISI 4150 Steel', 'AISI 4340 Steel', 'Steel 4340', 'Krupp E22 Steel', 'Krupp E22 Formula', 'US Class 4 RHA (WWII AXS-488)', 'Custom'].includes(p))).concat(['Custom']);

        case 'Hypoelastic':
        case 'Johnson-Cook + Mie-Grüneisen':
        case 'Johnson-Cook':
            return getSolidPresets();

        case 'CREST Reactive Burn':
            // Only published AWE CREST calibrations (Handley 2006; Cartwright 2016) are shipped.
            return (MPM_MATERIAL_CATEGORIES.find(c => c.category === 'CREST Reactive Burn Presets')?.presets || []).concat(['Custom']);

        case 'JWL Programmed Burn':
            return (MPM_MATERIAL_CATEGORIES.find(c => c.category === 'JWL Programmed Burn Presets')?.presets || []).concat(['Custom']);

        case 'Lee-Tarver Ignition & Growth':
            // Only published LLNL calibrations are shipped (converted once to SI from cm-g-us-Mbar).
            return (MPM_MATERIAL_CATEGORIES.find(c => c.category === 'Lee-Tarver Ignition & Growth Presets')?.presets || []).concat(['Custom']);

        case 'RHT Concrete':
            return [
                'Normal-Strength Concrete C35/45 (RHT Default)',
                'Standard Structural Concrete C30/37 (RHT)',
                'High-Strength Concrete C60/75 (RHT)',
                'High-Performance Concrete C80/95 (RHT)',
                'Ultra-High Performance Concrete UHPC 140 (RHT)',
                'Low-Strength Blast Berm Concrete C20/25 (RHT)'
            ].concat(
                MPM_MATERIAL_CATEGORIES.find(c => c.category === 'Concrete & Masonry Strength Grades')?.presets || []
            ).concat(['Custom']);

        case 'Karagozian & Case (K&C)':
            return [
                'Normal-Strength Concrete C35/45 (K&C Auto MAT_072R3)',
                'Standard Structural Concrete C30/37 (K&C Auto)',
                'High-Strength Concrete C60/75 (K&C Auto)',
                'High-Performance Concrete C80/95 (K&C Auto)',
                'Ultra-High Performance Concrete UHPC 140 (K&C Auto)'
            ].concat(
                MPM_MATERIAL_CATEGORIES.find(c => c.category === 'Concrete & Masonry Strength Grades')?.presets || []
            ).concat(['Custom']);

        case 'CSCM Concrete':
            return [
                'Normal-Strength Concrete C35/45 (CSCM MAT_159 Standard)',
                'Standard Structural Concrete C30/37 (CSCM)',
                'High-Strength Concrete C60/75 (CSCM)',
                'High-Performance Concrete C80/95 (CSCM)',
                'Ultra-High Performance Concrete UHPC 140 (CSCM)'
            ].concat(
                MPM_MATERIAL_CATEGORIES.find(c => c.category === 'Concrete & Masonry Strength Grades')?.presets || []
            ).concat(['Custom']);

        case 'Drucker-Prager':
        case 'Mohr-Coulomb':
        case 'Geological Cap (MAT_025)':
        case 'Geological Cap':
            return (MPM_MATERIAL_CATEGORIES.find(c => c.category === 'Soils, Rocks & Geomaterial Strengths')?.presets || [])
                .concat(MPM_MATERIAL_CATEGORIES.find(c => c.category === 'Concrete & Masonry Strength Grades')?.presets || [])
                .concat(['Custom']);

        case 'Hoek-Brown Rock':
            return [
                'Westerly Granite',
                'Basalt (Hard Igneous Rock)',
                'Berea Sandstone',
                'Limestone (Solnhofen)',
                'Shale (Sedimentary Rock)',
                'Ice / Permafrost (-5°C)'
            ].concat(
                MPM_MATERIAL_CATEGORIES.find(c => c.category === 'Soils, Rocks & Geomaterial Strengths')?.presets || []
            ).concat(['Custom']);

        case 'Ideal Gas':
        case 'Air':
            return (MPM_MATERIAL_CATEGORIES.find(c => c.category.includes('Ideal Gas Presets'))?.presets || []).concat(['Custom']);

        case 'Ideal Gas Charge':
            return [
                'TNT (Ideal Gas Equivalent)',
                'C-4 (Ideal Gas Equivalent)',
                'Composition B (Ideal Gas Equivalent)',
                'PETN (Ideal Gas Equivalent)',
                'HMX (Ideal Gas Equivalent)',
                'RDX (Ideal Gas Equivalent)',
                'PBX 9501 (Ideal Gas Equivalent)',
                'PBX 9502 (Ideal Gas Equivalent)',
                'Nitromethane (Ideal Gas Equivalent)',
                'Custom'
            ];

        case 'JWL Detonation Gas':
        case 'JWL Charge':
            return (MPM_MATERIAL_CATEGORIES.find(c => c.category.includes('JWL Detonation Gas Presets'))?.presets || []).concat(['Custom']);

        default:
            return ['Custom'];
    }
}

export interface CategorizedPresetGroup {
    category: string;
    presets: string[];
}

export function getCategorizedPresetsForModel(modelName: string): CategorizedPresetGroup[] {
    const validPresets = new Set(getPresetsForConstitutiveModel(modelName));
    const result: CategorizedPresetGroup[] = [];

    // Special top-level groups for dedicated models if applicable
    if (modelName === 'CREST Reactive Burn') {
        const crestPresets = (MPM_MATERIAL_CATEGORIES.find(c => c.category === 'CREST Reactive Burn Presets')?.presets || []).filter(p => validPresets.has(p));
        if (crestPresets.length > 0) result.push({ category: 'AWE CREST Calibrations (published)', presets: crestPresets });
    } else if (modelName === 'Lee-Tarver Ignition & Growth') {
        const ltPresets = (MPM_MATERIAL_CATEGORIES.find(c => c.category === 'Lee-Tarver Ignition & Growth Presets')?.presets || []).filter(p => validPresets.has(p));
        if (ltPresets.length > 0) result.push({ category: 'LLNL Ignition & Growth Calibrations (published)', presets: ltPresets });
    } else if (modelName === 'JWL Programmed Burn') {
        const jwlPresets = (MPM_MATERIAL_CATEGORIES.find(c => c.category === 'JWL Programmed Burn Presets')?.presets || []).filter(p => validPresets.has(p));
        if (jwlPresets.length > 0) {
            result.push({
                category: 'JWL Programmed Burn Calibrations',
                presets: jwlPresets
            });
        }
    } else if (modelName === 'RHT Concrete') {
        const rhtPresets = [
            'Normal-Strength Concrete C35/45 (RHT Default)',
            'Standard Structural Concrete C30/37 (RHT)',
            'High-Strength Concrete C60/75 (RHT)',
            'High-Performance Concrete C80/95 (RHT)',
            'Ultra-High Performance Concrete UHPC 140 (RHT)',
            'Low-Strength Blast Berm Concrete C20/25 (RHT)'
        ].filter(p => validPresets.has(p));
        if (rhtPresets.length > 0) {
            result.push({
                category: 'RHT Concrete Benchmark Grades',
                presets: rhtPresets
            });
        }
    } else if (modelName === 'Karagozian & Case (K&C)') {
        const kcPresets = [
            'Normal-Strength Concrete C35/45 (K&C Auto MAT_072R3)',
            'Standard Structural Concrete C30/37 (K&C Auto)',
            'High-Strength Concrete C60/75 (K&C Auto)',
            'High-Performance Concrete C80/95 (K&C Auto)',
            'Ultra-High Performance Concrete UHPC 140 (K&C Auto)'
        ].filter(p => validPresets.has(p));
        if (kcPresets.length > 0) {
            result.push({
                category: 'K&C Concrete Benchmark Grades',
                presets: kcPresets
            });
        }
    } else if (modelName === 'CSCM Concrete') {
        const cscmPresets = [
            'Normal-Strength Concrete C35/45 (CSCM MAT_159 Standard)',
            'Standard Structural Concrete C30/37 (CSCM)',
            'High-Strength Concrete C60/75 (CSCM)',
            'High-Performance Concrete C80/95 (CSCM)',
            'Ultra-High Performance Concrete UHPC 140 (CSCM)'
        ].filter(p => validPresets.has(p));
        if (cscmPresets.length > 0) {
            result.push({
                category: 'CSCM Concrete Benchmark Grades',
                presets: cscmPresets
            });
        }
    } else if (modelName === 'Ideal Gas Charge') {
        const igPresets = [
            'TNT (Ideal Gas Equivalent)',
            'C-4 (Ideal Gas Equivalent)',
            'Composition B (Ideal Gas Equivalent)',
            'PETN (Ideal Gas Equivalent)',
            'HMX (Ideal Gas Equivalent)',
            'RDX (Ideal Gas Equivalent)',
            'PBX 9501 (Ideal Gas Equivalent)',
            'PBX 9502 (Ideal Gas Equivalent)',
            'Nitromethane (Ideal Gas Equivalent)',
        ].filter(p => validPresets.has(p));
        if (igPresets.length > 0) {
            result.push({
                category: 'Ideal Gas Blast Charge Equivalents',
                presets: igPresets
            });
        }
    } else if (modelName === 'Linear Elastic') {
        const elasticPresets = [
            'Aluminum 6061-T6 (Elastic)',
            'Titanium Ti-6Al-4V (Elastic)',
            'Structural Concrete C30 (Elastic)',
            'Tempered Glass (Elastic)'
        ].filter(p => validPresets.has(p));
        if (elasticPresets.length > 0) {
            result.push({
                category: 'Linear Elastic Benchmark Presets',
                presets: elasticPresets
            });
        }
    } else if (modelName === 'Steinberg-Guinan') {
        const sgCalibrated = [
            'AISI 4340 Steel',
            'Stainless Steel 304',
            'Aluminum 6061-T6',
            'Copper (OFHC)',
            'Titanium Ti-6Al-4V',
            'Tantalum (Pure)',
            'Tungsten (Pure)'
        ].filter(p => validPresets.has(p));
        if (sgCalibrated.length > 0) {
            result.push({
                category: 'Steinberg-Guinan High-Rate LLNL Calibrations',
                presets: sgCalibrated
            });
        }
    }

    // Iterate master categories and add matching presets
    for (const cat of MPM_MATERIAL_CATEGORIES) {
        if (cat.category === 'Custom Settings') continue;
        const alreadyAdded = new Set(result.flatMap(g => g.presets));
        const matching = cat.presets.filter(p => validPresets.has(p) && !alreadyAdded.has(p));
        if (matching.length > 0) {
            result.push({
                category: cat.category,
                presets: matching
            });
        }
    }

    // Guarantee any remaining unassigned presets get added
    const alreadyAddedSet = new Set(result.flatMap(g => g.presets));
    const unassigned = [...validPresets].filter(p => p !== 'Custom' && !alreadyAddedSet.has(p));
    if (unassigned.length > 0) {
        const unassignedMap: Record<string, string[]> = {};
        for (const p of unassigned) {
            const cat = MPM_MATERIAL_PRESETS[p]?.category || 'General Material Presets';
            if (!unassignedMap[cat]) unassignedMap[cat] = [];
            unassignedMap[cat].push(p);
        }
        for (const [catName, pList] of Object.entries(unassignedMap)) {
            result.push({
                category: catName,
                presets: pList
            });
        }
    }

    if (validPresets.has('Custom')) {
        result.push({
            category: 'Custom Settings',
            presets: ['Custom']
        });
    }

    return result;
}

export function getDefaultPresetForModel(modelName: string): string {
    if (modelName === 'Johnson-Cook + Mie-Grüneisen' || modelName === 'Johnson-Cook') return 'Structural Steel (A36)';
    if (modelName === 'Steinberg-Guinan') return 'Copper (OFHC)';
    if (modelName === 'Hypoelastic') return 'Structural Steel (A36)';
    if (modelName === 'Linear Elastic') return 'Structural Steel (A36)';
    if (modelName === 'Hyperelastic (Yeoh)') return 'Silicone Rubber (Yeoh)';
    if (modelName === 'Hyperelastic (Mooney-Rivlin)') return 'Nitrile Rubber (Mooney-Rivlin)';
    if (modelName === 'Crushable Foam') return 'Alporas Aluminum Foam (400 kg/m³)';
    if (modelName === 'Johnson-Holmquist JH-2') return 'Silicon Carbide (SiC)';
    if (modelName === 'Concrete Damage Plasticity (CDP)') return 'Structural Concrete C30 (CDP)';
    if (modelName === 'Hill48 Orthotropic') return 'Rolled Armor Steel (Hill48)';
    if (modelName === 'Tait Water') return 'Liquid Water (Isentropic Modified Tait)';
    if (modelName === 'CREST Reactive Burn') return 'EDC37 (CREST Reactive Burn)';
    if (modelName === 'JWL Programmed Burn') return 'C-4 (Composition C-4) - JWL Programmed Burn';
    if (modelName === 'Lee-Tarver Ignition & Growth') return 'PBX 9501 (LLNL Ignition & Growth)';
    if (modelName === 'RHT Concrete') return 'Normal-Strength Concrete C35/45 (RHT Default)';
    if (modelName === 'Karagozian & Case (K&C)') return 'Normal-Strength Concrete C35/45 (K&C Auto MAT_072R3)';
    if (modelName === 'CSCM Concrete') return 'Normal-Strength Concrete C35/45 (CSCM MAT_159 Standard)';
    if (modelName === 'Drucker-Prager' || modelName === 'Mohr-Coulomb' || modelName === 'Geological Cap (MAT_025)' || modelName === 'Geological Cap') {
        return 'Dense Compacted Sand (Dr = 85%)';
    }
    if (modelName === 'Hoek-Brown Rock') return 'Westerly Granite';
    if (modelName === 'Ideal Gas' || modelName === 'Air') return 'Air (Standard STP, gamma=1.4)';
    if (modelName === 'Ideal Gas Charge') return 'TNT (Ideal Gas Equivalent)';
    if (modelName === 'JWL Detonation Gas' || modelName === 'JWL Charge') return 'TNT (Trinitrotoluene)';
    const list = getPresetsForConstitutiveModel(modelName);
    return list.length > 0 ? list[0] : 'Custom';
}

// =========================================================================
// Centralized Constitutive Model Semantic Predicates (Single Source of Truth)
// =========================================================================

export function isIdealGasAirMaterial(modelName: unknown): boolean {
    const m = String(modelName || '').trim();
    return m === 'Ideal Gas' || m === 'Air';
}

export function isIdealGasChargeMaterial(modelName: unknown): boolean {
    return String(modelName || '').trim() === 'Ideal Gas Charge';
}

export function isJWLGasMaterial(modelName: unknown): boolean {
    const m = String(modelName || '').trim();
    return m === 'JWL Detonation Gas' || m === 'JWL Charge';
}

export function isEnergeticSolidMaterial(modelName: unknown): boolean {
    const m = String(modelName || '').trim();
    return m === 'CREST Reactive Burn' || m === 'JWL Programmed Burn' || m === 'Lee-Tarver Ignition & Growth';
}

export function isAnyExplosiveMaterial(modelName: unknown): boolean {
    return isJWLGasMaterial(modelName) || isIdealGasChargeMaterial(modelName) || isEnergeticSolidMaterial(modelName);
}

export function isConcreteMaterialModel(modelName: unknown): boolean {
    const m = String(modelName || '').trim();
    return (
        m === 'RHT Concrete' ||
        m === 'Karagozian & Case (K&C)' ||
        m === 'CSCM Concrete' ||
        m === 'Concrete Damage Plasticity (CDP)'
    );
}

export function isGeomaterialModel(modelName: unknown): boolean {
    const m = String(modelName || '').trim();
    return (
        m === 'Drucker-Prager' ||
        m === 'Mohr-Coulomb' ||
        m === 'Geological Cap (MAT_025)' ||
        m === 'Geological Cap' ||
        m === 'Hoek-Brown Rock'
    );
}

export function isHyperelasticModel(modelName: unknown): boolean {
    const m = String(modelName || '').trim();
    return m === 'Hyperelastic (Yeoh)' || m === 'Hyperelastic (Mooney-Rivlin)';
}

export function isWaterMaterialModel(modelName: unknown): boolean {
    const m = String(modelName || '').trim();
    return m === 'Tait Water' || m === 'Water';
}

export function isFluidOrGasModel(modelName: unknown): boolean {
    return (
        isIdealGasAirMaterial(modelName) ||
        isJWLGasMaterial(modelName) ||
        isIdealGasChargeMaterial(modelName) ||
        isWaterMaterialModel(modelName)
    );
}

/**
 * Single source of truth for the 'composition' dropdown of JWL Detonation Gas charges.
 * Derived from the verified 'JWL Detonation Gas Presets' records above so the Material-node
 * composition selector can never drift from the preset registry (it previously held four
 * hand-copied tables with different, unsourced values).
 */
export function getExplosiveCompositionTable(): Record<string, Record<string, number>> {
    const table: Record<string, Record<string, number>> = {};
    for (const p of Object.values(MPM_MATERIAL_PRESETS)) {
        if (p.category !== 'JWL Detonation Gas Presets' || !p.composition) continue;
        table[p.composition] = {
            rho: p.rho ?? p.density ?? 0,
            detonation_energy: p.detonation_energy ?? 0,
            det_vel: p.det_vel ?? 0,
            jwl_A: p.jwl_A ?? 0,
            jwl_B: p.jwl_B ?? 0,
            jwl_R1: p.jwl_R1 ?? 0,
            jwl_R2: p.jwl_R2 ?? 0,
            jwl_omega: p.jwl_omega ?? 0
        };
    }
    return table;
}
